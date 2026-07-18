//! Port of `gliner2.model.Extractor` — **inference-only**: the DeBERTa-v2
//! backbone (via `candle-transformers`) plus the GLiNER2 heads
//! (`span_rep`/`classifier`/`count_pred`/`count_embed`), and
//! `from_pretrained` (local directory or Hugging Face Hub repo id).
//!
//! Dropped vs. upstream: `push_to_hub`, `save_pretrained`, `quantize()`,
//! `compile()`, LoRA adapter methods, and the embedding-resize-mismatch
//! fallback in `from_pretrained` (that fallback only matters when loading a
//! checkpoint whose saved embedding matrix predates a later
//! `resize_token_embeddings` call — every officially published
//! `fastino/gliner2-*` checkpoint already has a fully resized, consistent
//! embedding matrix, since `Extractor.save_pretrained` always saves *after*
//! resizing).

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::debertav2::{Config as DebertaV2Config, DebertaV2Model};
use serde::Deserialize;
use tokenizers::Tokenizer;

use crate::error::{GlinerError, Result};
use crate::model::count_embed::CountEmbed;
use crate::model::heads::{Mlp, SpanMarkerV0};

/// Port of `ExtractorConfig` (the top-level `config.json`, distinct from the
/// encoder's own `encoder_config/config.json`).
#[derive(Debug, Clone, Deserialize)]
pub struct ExtractorConfig {
    pub model_name: String,
    #[serde(default = "default_max_width")]
    pub max_width: usize,
    #[serde(default = "default_counting_layer")]
    pub counting_layer: String,
    #[serde(default = "default_token_pooling")]
    pub token_pooling: String,
    #[serde(default)]
    pub max_len: Option<usize>,
}

fn default_max_width() -> usize {
    8
}
fn default_counting_layer() -> String {
    "count_lstm".to_string()
}
fn default_token_pooling() -> String {
    "first".to_string()
}

pub struct Extractor {
    pub encoder: DebertaV2Model,
    pub span_rep: SpanMarkerV0,
    pub classifier: Mlp,
    pub count_pred: Mlp,
    pub count_embed: CountEmbed,
    pub max_width: usize,
    pub hidden_size: usize,
    pub device: Device,
    pub dtype: DType,
}

/// Everything `from_pretrained` produces: the model plus the raw tokenizer
/// and config, so callers (`engine.rs`) can build a `SchemaEncoder` around
/// the same tokenizer instance.
pub struct LoadedModel {
    pub extractor: Extractor,
    pub tokenizer: Tokenizer,
    pub config: ExtractorConfig,
}

fn resolve_file(repo_or_dir: &str, filename: &str) -> Result<PathBuf> {
    let local = Path::new(repo_or_dir);
    if local.is_dir() {
        return Ok(local.join(filename));
    }
    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.model(repo_or_dir.to_string());
    Ok(repo.get(filename)?)
}

impl Extractor {
    /// Port of `Extractor.from_pretrained` (inference path only — no
    /// `quantize`/`compile`/`map_location` kwargs; move the returned model
    /// with candle's own `Device`/`DType` APIs instead).
    pub fn from_pretrained(repo_or_dir: &str, device: &Device) -> Result<LoadedModel> {
        let config_path = resolve_file(repo_or_dir, "config.json")?;
        let config: ExtractorConfig =
            serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;

        let encoder_config_path = resolve_file(repo_or_dir, "encoder_config/config.json")?;
        let encoder_cfg_raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&encoder_config_path)?)?;
        if let Some(model_type) = encoder_cfg_raw.get("model_type").and_then(|v| v.as_str()) {
            if model_type != "deberta-v2" {
                return Err(GlinerError::UnsupportedModel(format!(
                    "encoder model_type {model_type:?} is not supported by this port \
                     (only deberta-v2 / deberta-v3 checkpoints are, via candle-transformers' \
                     DebertaV2Model — GLiNER2's Python side supports any AutoModel architecture, \
                     this Rust port intentionally does not)"
                )));
            }
        }
        let encoder_config: DebertaV2Config = serde_json::from_value(encoder_cfg_raw)?;

        let tokenizer_path = resolve_file(repo_or_dir, "tokenizer.json")?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| GlinerError::Other(format!("failed to load tokenizer.json: {e}")))?;

        let weights_path = resolve_file(repo_or_dir, "model.safetensors")?;
        let dtype = DType::F32;
        // SAFETY: standard candle mmap-based safetensors loading; the file is
        // opened read-only and not mutated for the lifetime of the VarBuilder.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, device)? };

        let hidden_size = encoder_config.hidden_size;
        let encoder = DebertaV2Model::load(vb.pp("encoder"), &encoder_config)?;
        let span_rep = SpanMarkerV0::load(
            vb.pp("span_rep").pp("span_rep_layer"),
            hidden_size,
            config.max_width,
        )?;
        let classifier =
            Mlp::load_single_hidden(vb.pp("classifier"), hidden_size, hidden_size * 2, 1)?;
        let count_pred =
            Mlp::load_single_hidden(vb.pp("count_pred"), hidden_size, hidden_size * 2, 20)?;
        let count_embed =
            CountEmbed::load(vb.pp("count_embed"), &config.counting_layer, hidden_size)?;

        let extractor = Extractor {
            encoder,
            span_rep,
            classifier,
            count_pred,
            count_embed,
            max_width: config.max_width,
            hidden_size,
            device: device.clone(),
            dtype,
        };

        Ok(LoadedModel {
            extractor,
            tokenizer,
            config,
        })
    }

    /// Port of `Extractor._encode_batch`'s encoder call (the embedding
    /// extraction half lives on `SchemaEncoder`, matching upstream's module
    /// boundary between `model.py` and `processor.py`).
    pub fn encode(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        Ok(self
            .encoder
            .forward(input_ids, None, Some(attention_mask.clone()))?)
    }

    /// Port of `Extractor.compute_span_rep` for one sample. The training-only
    /// `span_mask`/`spans_idx` outputs are dropped: `engine.py`'s inference
    /// path (`_extract_span_result` et al.) never reads them — spans outside
    /// `[0, text_len)` are filtered by `_find_spans` using array bounds
    /// alone, not the mask, so out-of-range grid cells just need *some*
    /// in-bounds (start, end) pair to gather safely, never a masked one.
    ///
    /// `token_embeddings`: (L, D). Returns (L, max_width, D).
    pub fn compute_span_rep(&self, token_embeddings: &Tensor) -> Result<Tensor> {
        let (l, _d) = token_embeddings.dims2()?;
        let w = self.max_width;
        let device = token_embeddings.device();

        let mut idx = Vec::with_capacity(l * w * 2);
        for start in 0..l {
            for width in 0..w {
                let end = (start + width).min(l.saturating_sub(1));
                idx.push(start as u32);
                idx.push(end as u32);
            }
        }
        let span_idx = Tensor::from_vec(idx, (1, l * w, 2), device)?;
        let h = token_embeddings.unsqueeze(0)?;
        let span_rep = self.span_rep.forward(&h, &span_idx)?; // (1, L, W, D)
        Ok(span_rep.squeeze(0)?)
    }
}
