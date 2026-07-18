//! Port of `gliner2.processor.SchemaTransformer` — **inference-only**.
//!
//! `SchemaTransformer` branches heavily on `self.is_training`; every branch
//! gated by `if sampling` (label shuffling/dropping/synthetic labels/
//! negative-span masking) is dead code once `is_training` is permanently
//! `false`, and `_build_outputs` (ground-truth span/label construction for
//! the training loss) is never read by the inference path in `engine.py`.
//! Both are dropped here — see the crate README for the full rationale.
//!
//! One deliberate improvement over upstream: Python's
//! `_process_json_structures` computes the union of field names across
//! occurrences via `set(...)`, whose iteration order depends on Python's
//! (randomized-by-default) string hashing — i.e. even upstream's field order
//! in the prompt is not fully deterministic across process restarts. We use
//! first-seen insertion order instead, which is deterministic and matches
//! upstream exactly in the common case of one occurrence per structure
//! (`extract_json`'s usage pattern).

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use crate::error::{GlinerError, Result};
use crate::schema::SchemaDoc;
use crate::word_splitter::{self, WordToken};

// =============================================================================
// Special tokens
// =============================================================================

pub const SEP_STRUCT: &str = "[SEP_STRUCT]";
pub const SEP_TEXT: &str = "[SEP_TEXT]";
pub const P_TOKEN: &str = "[P]";
pub const C_TOKEN: &str = "[C]";
pub const E_TOKEN: &str = "[E]";
pub const R_TOKEN: &str = "[R]";
pub const L_TOKEN: &str = "[L]";
pub const EXAMPLE_TOKEN: &str = "[EXAMPLE]";
pub const OUTPUT_TOKEN: &str = "[OUTPUT]";
pub const DESC_TOKEN: &str = "[DESCRIPTION]";

pub const SPECIAL_TOKENS: &[&str] = &[
    SEP_STRUCT,
    SEP_TEXT,
    P_TOKEN,
    C_TOKEN,
    E_TOKEN,
    R_TOKEN,
    L_TOKEN,
    EXAMPLE_TOKEN,
    OUTPUT_TOKEN,
    DESC_TOKEN,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenPooling {
    First,
    Mean,
    Max,
}

impl TokenPooling {
    pub fn from_str_or_default(s: &str) -> Self {
        match s {
            "mean" => TokenPooling::Mean,
            "max" => TokenPooling::Max,
            _ => TokenPooling::First,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskType {
    JsonStructures,
    Entities,
    Relations,
    Classifications,
}

/// Mirrors Python's `example_mode` states. `FewShot` is only ever selected
/// during training (`is_training=True`); kept here for documentation
/// fidelity even though our inference-only port never constructs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum ExampleMode {
    None,
    Descriptions,
    FewShot,
    Both,
}

// =============================================================================
// Output records
// =============================================================================

/// One schema block's rendered prompt tokens + which task it belongs to.
#[derive(Debug, Clone)]
pub struct SchemaBlock {
    pub tokens: Vec<String>,
    pub task_type: TaskType,
}

/// Port of `TransformedRecord` (training-loss fields dropped).
#[derive(Debug, Clone)]
pub struct TransformedRecord {
    pub input_ids: Vec<u32>,
    pub schema_tokens_list: Vec<Vec<String>>,
    pub task_types: Vec<TaskType>,
    pub text_tokens: Vec<String>,
    pub start_token_idx: Vec<usize>,
    pub end_token_idx: Vec<usize>,
    pub text: String,
    pub schema: SchemaDoc,
    /// One entry per distinct text word, each holding every subword
    /// position belonging to that word (in order) — lets embedding
    /// extraction support first/mean/max pooling uniformly.
    pub text_word_subword_positions: Vec<Vec<usize>>,
    /// Per schema block, the subword positions of its `[P]`/`[C]`/`[E]`/
    /// `[R]`/`[L]` marker tokens, in declaration order (`[P]` first).
    pub schema_special_positions: Vec<Vec<usize>>,
}

/// GPU/CPU-ready batch built from a list of [`TransformedRecord`]s.
pub struct PreprocessedBatch {
    pub input_ids: Tensor,      // (batch, max_seq_len) u32
    pub attention_mask: Tensor, // (batch, max_seq_len) u32
    pub original_lengths: Vec<usize>,
    pub task_types: Vec<Vec<TaskType>>,
    pub text_tokens: Vec<Vec<String>>,
    pub schema_tokens_list: Vec<Vec<Vec<String>>>,
    pub start_mappings: Vec<Vec<usize>>,
    pub end_mappings: Vec<Vec<usize>>,
    pub original_texts: Vec<String>,
    pub original_schemas: Vec<SchemaDoc>,
    pub text_word_subword_positions: Vec<Vec<Vec<usize>>>,
    pub schema_special_positions: Vec<Vec<Vec<usize>>>,
}

impl PreprocessedBatch {
    pub fn len(&self) -> usize {
        self.original_texts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// =============================================================================
// SchemaEncoder (port of SchemaTransformer, inference-only)
// =============================================================================

pub struct SchemaEncoder {
    tokenizer: Tokenizer,
    pub token_pooling: TokenPooling,
    special_ids: HashSet<u32>,
    cache: Mutex<HashMap<String, Vec<String>>>,
}

impl SchemaEncoder {
    pub fn new(mut tokenizer: Tokenizer, token_pooling: TokenPooling) -> Result<Self> {
        let missing: Vec<tokenizers::AddedToken> = SPECIAL_TOKENS
            .iter()
            .filter(|t| tokenizer.token_to_id(t).is_none())
            .map(|t| tokenizers::AddedToken::from(t.to_string(), true))
            .collect();
        if !missing.is_empty() {
            let _ = tokenizer.add_special_tokens(missing);
        }

        let special_ids: HashSet<u32> = [P_TOKEN, C_TOKEN, E_TOKEN, R_TOKEN, L_TOKEN]
            .iter()
            .filter_map(|t| tokenizer.token_to_id(t))
            .collect();
        if special_ids.len() != 5 {
            return Err(GlinerError::Other(
                "tokenizer is missing one or more GLiNER2 special tokens after add_special_tokens"
                    .into(),
            ));
        }

        Ok(Self {
            tokenizer,
            token_pooling,
            special_ids,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    fn tokenize_cached(&self, token: &str) -> Result<Vec<String>> {
        if let Some(hit) = self.cache.lock().unwrap().get(token) {
            return Ok(hit.clone());
        }
        let encoding = self
            .tokenizer
            .encode(token, false)
            .map_err(|e| GlinerError::Other(format!("tokenize({token:?}) failed: {e}")))?;
        let toks: Vec<String> = encoding.get_tokens().to_vec();
        self.cache
            .lock()
            .unwrap()
            .insert(token.to_string(), toks.clone());
        Ok(toks)
    }

    // =========================================================================
    // Public entry point: one text + schema -> TransformedRecord
    // =========================================================================

    pub fn transform_record(
        &self,
        text: &str,
        schema: &SchemaDoc,
        max_len: Option<usize>,
    ) -> Result<TransformedRecord> {
        let prefix = build_classification_prefix(schema);

        let mut words: Vec<WordToken> = word_splitter::split(text, true);
        if let Some(max_len) = max_len {
            words.truncate(max_len);
        }

        // NB: `start_token_idx`/`end_token_idx` intentionally cover only the
        // real words, NOT the prefix — this mirrors Python exactly
        // (`start_idx_map`/`end_idx_map` are built before `prefix` is
        // prepended to `text_tokens`). Engine-side code derives the prefix
        // region as `text_tokens.len() - start_token_idx.len()`, exactly
        // like Python's `text_tokens[:-text_len]`.
        let mut text_tokens: Vec<String> = Vec::with_capacity(prefix.len() + words.len());
        let mut start_token_idx: Vec<usize> = Vec::with_capacity(words.len());
        let mut end_token_idx: Vec<usize> = Vec::with_capacity(words.len());
        text_tokens.extend(prefix);
        for w in &words {
            text_tokens.push(w.text.clone());
            start_token_idx.push(w.start);
            end_token_idx.push(w.end);
        }

        let blocks = infer_from_json(schema);
        let schema_tokens_list: Vec<Vec<String>> =
            blocks.iter().map(|b| b.tokens.clone()).collect();
        let task_types: Vec<TaskType> = blocks.iter().map(|b| b.task_type).collect();

        let formatted = self.format_input_with_mapping(&schema_tokens_list, &text_tokens)?;

        Ok(TransformedRecord {
            input_ids: formatted.input_ids,
            schema_tokens_list,
            task_types,
            text_tokens,
            start_token_idx,
            end_token_idx,
            text: text.to_string(),
            schema: schema.clone(),
            text_word_subword_positions: formatted.text_word_subword_positions,
            schema_special_positions: formatted.schema_special_positions,
        })
    }

    // =========================================================================
    // Internal: subword construction + routing indices
    // =========================================================================

    fn format_input_with_mapping(
        &self,
        schema_tokens_list: &[Vec<String>],
        text_tokens: &[String],
    ) -> Result<FormattedInput> {
        let num_schemas = schema_tokens_list.len();
        let text_schema_idx = num_schemas;

        // Build the flat combined token stream, same shape as Python's
        // `combined = struct1 + [SEP_STRUCT] + struct2 + ... + [SEP_TEXT] + text_tokens`.
        let mut flat: Vec<&str> = Vec::new();
        for (i, block) in schema_tokens_list.iter().enumerate() {
            flat.extend(block.iter().map(|s| s.as_str()));
            if i + 1 < schema_tokens_list.len() {
                flat.push(SEP_STRUCT);
            }
        }
        flat.push(SEP_TEXT);
        flat.extend(text_tokens.iter().map(|s| s.as_str()));

        let mut subwords: Vec<String> = Vec::new();
        let mut text_word_positions: Vec<Vec<usize>> = Vec::new();
        let mut schema_special_positions: Vec<Vec<usize>> = vec![Vec::new(); num_schemas];

        let mut current_schema = 0usize;
        let mut found_sep = false;
        let mut last_text_orig: Option<usize> = None;

        for (orig_idx, token) in flat.iter().enumerate() {
            let (seg_type, schema_idx) = if *token == SEP_TEXT {
                found_sep = true;
                (SegType::Sep, text_schema_idx)
            } else if !found_sep {
                let idx = current_schema;
                if *token == SEP_STRUCT {
                    current_schema += 1;
                }
                (SegType::Schema, idx)
            } else {
                (SegType::Text, text_schema_idx)
            };

            let subword_pos = subwords.len();
            let sub_tokens = self.tokenize_cached(token)?;
            let n_sub = sub_tokens.len();
            subwords.extend(sub_tokens.iter().cloned());

            match seg_type {
                SegType::Text if n_sub > 0 => {
                    if last_text_orig != Some(orig_idx) {
                        text_word_positions.push(Vec::new());
                        last_text_orig = Some(orig_idx);
                    }
                    let bucket = text_word_positions.last_mut().expect("just pushed");
                    bucket.extend(subword_pos..subword_pos + n_sub);
                }
                SegType::Schema => {
                    if let Some(first) = sub_tokens.first() {
                        if let Some(tid) = self.tokenizer.token_to_id(first) {
                            if self.special_ids.contains(&tid) {
                                schema_special_positions[schema_idx].push(subword_pos);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let input_ids: Vec<u32> = subwords
            .iter()
            .map(|t| {
                self.tokenizer
                    .token_to_id(t)
                    .ok_or_else(|| GlinerError::Other(format!("unknown token in vocab: {t:?}")))
            })
            .collect::<Result<_>>()?;

        Ok(FormattedInput {
            input_ids,
            text_word_subword_positions: text_word_positions,
            schema_special_positions,
        })
    }

    // =========================================================================
    // Batch padding
    // =========================================================================

    pub fn pad_batch(
        &self,
        records: &[TransformedRecord],
        device: &Device,
    ) -> Result<PreprocessedBatch> {
        if records.is_empty() {
            return Ok(PreprocessedBatch {
                input_ids: Tensor::zeros((0, 0), DType::U32, device)?,
                attention_mask: Tensor::zeros((0, 0), DType::U32, device)?,
                original_lengths: Vec::new(),
                task_types: Vec::new(),
                text_tokens: Vec::new(),
                schema_tokens_list: Vec::new(),
                start_mappings: Vec::new(),
                end_mappings: Vec::new(),
                original_texts: Vec::new(),
                original_schemas: Vec::new(),
                text_word_subword_positions: Vec::new(),
                schema_special_positions: Vec::new(),
            });
        }

        let max_len = records.iter().map(|r| r.input_ids.len()).max().unwrap_or(0);
        let batch_size = records.len();

        let mut input_ids_flat = vec![0u32; batch_size * max_len];
        let mut attn_flat = vec![0u32; batch_size * max_len];
        let mut original_lengths = Vec::with_capacity(batch_size);

        for (i, rec) in records.iter().enumerate() {
            let seq_len = rec.input_ids.len();
            input_ids_flat[i * max_len..i * max_len + seq_len].copy_from_slice(&rec.input_ids);
            for j in 0..seq_len {
                attn_flat[i * max_len + j] = 1;
            }
            original_lengths.push(seq_len);
        }

        let input_ids = Tensor::from_vec(input_ids_flat, (batch_size, max_len), device)?;
        let attention_mask = Tensor::from_vec(attn_flat, (batch_size, max_len), device)?;

        Ok(PreprocessedBatch {
            input_ids,
            attention_mask,
            original_lengths,
            task_types: records.iter().map(|r| r.task_types.clone()).collect(),
            text_tokens: records.iter().map(|r| r.text_tokens.clone()).collect(),
            schema_tokens_list: records
                .iter()
                .map(|r| r.schema_tokens_list.clone())
                .collect(),
            start_mappings: records.iter().map(|r| r.start_token_idx.clone()).collect(),
            end_mappings: records.iter().map(|r| r.end_token_idx.clone()).collect(),
            original_texts: records.iter().map(|r| r.text.clone()).collect(),
            original_schemas: records.iter().map(|r| r.schema.clone()).collect(),
            text_word_subword_positions: records
                .iter()
                .map(|r| r.text_word_subword_positions.clone())
                .collect(),
            schema_special_positions: records
                .iter()
                .map(|r| r.schema_special_positions.clone())
                .collect(),
        })
    }

    // =========================================================================
    // Embedding extraction (called by the extraction engine after the encoder
    // forward pass) — port of `extract_embeddings_from_batch`.
    // =========================================================================

    /// `token_embeddings`: (batch, seq_len, hidden) encoder output.
    /// Returns, per sample: gathered/pooled text-word embeddings (n_words,
    /// hidden), and per-schema-block gathered marker-token embeddings
    /// (num_fields+1, hidden), `[P]` first.
    pub fn extract_embeddings(
        &self,
        token_embeddings: &Tensor,
        batch: &PreprocessedBatch,
    ) -> Result<(Vec<Tensor>, Vec<Vec<Tensor>>)> {
        let mut all_token_embs = Vec::with_capacity(batch.len());
        let mut all_schema_embs = Vec::with_capacity(batch.len());

        for i in 0..batch.len() {
            let sample = token_embeddings.narrow(0, i, 1)?.squeeze(0)?; // (seq_len, hidden)

            let word_embs = gather_pooled(
                &sample,
                &batch.text_word_subword_positions[i],
                self.token_pooling,
            )?;
            all_token_embs.push(word_embs);

            let mut schema_embs = Vec::with_capacity(batch.schema_special_positions[i].len());
            for positions in &batch.schema_special_positions[i] {
                schema_embs.push(gather_rows(&sample, positions)?);
            }
            all_schema_embs.push(schema_embs);
        }

        Ok((all_token_embs, all_schema_embs))
    }
}

/// Gather rows at `positions` from `sample` (seq_len, hidden) -> (positions.len(), hidden).
fn gather_rows(sample: &Tensor, positions: &[usize]) -> Result<Tensor> {
    if positions.is_empty() {
        let d = sample.dim(1)?;
        return Ok(Tensor::zeros((0, d), sample.dtype(), sample.device())?);
    }
    let idx: Vec<u32> = positions.iter().map(|&p| p as u32).collect();
    let idx_t = Tensor::from_vec(idx, positions.len(), sample.device())?;
    Ok(sample.index_select(&idx_t, 0)?)
}

/// Gather+pool one row per bucket in `buckets` (each bucket = the subword
/// positions belonging to one text word). Port of `_aggregate` +
/// `_extract_embeddings_fast`/`_extract_embeddings_loop` unified into a
/// single code path (see module doc comment).
fn gather_pooled(sample: &Tensor, buckets: &[Vec<usize>], pooling: TokenPooling) -> Result<Tensor> {
    if buckets.is_empty() {
        let d = sample.dim(1)?;
        return Ok(Tensor::zeros((0, d), sample.dtype(), sample.device())?);
    }

    // Fast path: "first" pooling (the default, and the only mode upstream
    // fully optimizes) is a single gather over each bucket's first position.
    if pooling == TokenPooling::First {
        let idx: Vec<u32> = buckets.iter().map(|b| b[0] as u32).collect();
        let idx_t = Tensor::from_vec(idx, buckets.len(), sample.device())?;
        return Ok(sample.index_select(&idx_t, 0)?);
    }

    let mut rows = Vec::with_capacity(buckets.len());
    for bucket in buckets {
        if bucket.len() == 1 {
            rows.push(gather_rows(sample, bucket)?.squeeze(0)?);
            continue;
        }
        let sub = gather_rows(sample, bucket)?; // (bucket_len, hidden)
        let row = match pooling {
            TokenPooling::Mean => sub.mean(0)?,
            TokenPooling::Max => sub.max(0)?,
            TokenPooling::First => unreachable!("handled by fast path above"),
        };
        rows.push(row);
    }
    Ok(Tensor::stack(&rows, 0)?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SegType {
    Schema,
    Sep,
    Text,
}

struct FormattedInput {
    input_ids: Vec<u32>,
    text_word_subword_positions: Vec<Vec<usize>>,
    schema_special_positions: Vec<Vec<usize>>,
}

// =============================================================================
// Schema -> prompt-token inference (deterministic, inference-only)
// =============================================================================

/// Port of `_build_classification_prefix`: renders `json_structures` fields
/// that have `choices` into an inline textual block prepended to the text
/// tokens, so `extract_json`'s choice-field lookup (`_find_choice_idx`) can
/// find each choice's position in the input later. Walks the flat
/// `json_structures` list in declaration order (not grouped by parent) —
/// matches upstream exactly.
fn build_classification_prefix(schema: &SchemaDoc) -> Vec<String> {
    let mut prefix_tokens = Vec::new();
    for (parent, fields) in &schema.json_structures {
        let cls_fields: Vec<&crate::schema::StructureField> =
            fields.iter().filter(|f| f.choices.is_some()).collect();

        let mut inner = Vec::new();
        for f in &cls_fields {
            let choices = f.choices.as_ref().expect("filtered above");
            inner.push(f.name.clone());
            inner.push("(".to_string());
            for (i, c) in choices.iter().enumerate() {
                if i > 0 {
                    inner.push("|".to_string());
                }
                inner.push(c.clone());
            }
            inner.push(")".to_string());
            inner.push(",".to_string());
        }

        if !inner.is_empty() {
            inner.pop(); // drop trailing comma
            let mut block = vec!["(".to_string(), format!("{parent}:")];
            block.extend(inner);
            block.push(")".to_string());
            prefix_tokens.extend(block);
        }
    }
    prefix_tokens
}

/// Port of `_infer_from_json`, deterministic-inference-only version (no
/// `structure_labels`/ground-truth output — unused by extraction).
fn infer_from_json(schema: &SchemaDoc) -> Vec<SchemaBlock> {
    let mut blocks = Vec::new();
    process_json_structures(schema, &mut blocks);
    process_entities(schema, &mut blocks);
    process_relations(schema, &mut blocks);
    process_classifications(schema, &mut blocks);
    blocks
}

fn process_json_structures(schema: &SchemaDoc, blocks: &mut Vec<SchemaBlock>) {
    // Group occurrences by parent, preserving first-seen order (see module
    // doc comment for why this differs from upstream's `set()`-based order).
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&Vec<crate::schema::StructureField>>> = HashMap::new();
    for (parent, fields) in &schema.json_structures {
        if !groups.contains_key(parent) {
            order.push(parent.clone());
        }
        groups.entry(parent.clone()).or_default().push(fields);
    }

    for parent in order {
        let occurrences = &groups[&parent];

        let mut chosen: Vec<String> = Vec::new();
        let mut seen = HashSet::new();
        for occ in occurrences {
            for f in occ.iter() {
                if seen.insert(f.name.clone()) {
                    chosen.push(f.name.clone());
                }
            }
        }
        if chosen.is_empty() {
            continue;
        }

        let descs: Vec<(String, String)> = chosen
            .iter()
            .filter_map(|name| {
                occurrences
                    .iter()
                    .flat_map(|occ| occ.iter())
                    .find(|f| &f.name == name)
                    .and_then(|f| f.description.clone())
                    .map(|d| (name.clone(), d))
            })
            .collect();

        let mode = if descs.is_empty() {
            ExampleMode::None
        } else {
            ExampleMode::Descriptions
        };

        blocks.push(SchemaBlock {
            tokens: transform_schema(&parent, &chosen, C_TOKEN, None, &[], &descs, mode),
            task_type: TaskType::JsonStructures,
        });
    }
}

fn process_entities(schema: &SchemaDoc, blocks: &mut Vec<SchemaBlock>) {
    if schema.entities.is_empty() {
        return;
    }
    let chosen = schema.entities.clone();
    let descs = &schema.entity_descriptions;
    let mode = if descs.is_empty() {
        ExampleMode::None
    } else {
        ExampleMode::Descriptions
    };

    blocks.push(SchemaBlock {
        tokens: transform_schema("entities", &chosen, E_TOKEN, None, &[], descs, mode),
        task_type: TaskType::Entities,
    });
}

fn process_relations(schema: &SchemaDoc, blocks: &mut Vec<SchemaBlock>) {
    for name in &schema.relations {
        blocks.push(SchemaBlock {
            tokens: transform_schema(
                name,
                &["head".to_string(), "tail".to_string()],
                R_TOKEN,
                None,
                &[],
                &[],
                ExampleMode::None,
            ),
            task_type: TaskType::Relations,
        });
    }
}

fn process_classifications(schema: &SchemaDoc, blocks: &mut Vec<SchemaBlock>) {
    for cfg in &schema.classifications {
        let descs = cfg.label_descriptions.clone().unwrap_or_default();
        // `is_training=False` -> `example_modes = ["both"]` deterministically.
        blocks.push(SchemaBlock {
            tokens: transform_schema(
                &cfg.task,
                &cfg.labels,
                L_TOKEN,
                cfg.prompt.as_deref(),
                &cfg.examples,
                &descs,
                ExampleMode::Both,
            ),
            task_type: TaskType::Classifications,
        });
    }
}

/// Port of `_transform_schema`.
fn transform_schema(
    parent: &str,
    fields: &[String],
    child_prefix: &str,
    prompt: Option<&str>,
    examples: &[(String, String)],
    label_descriptions: &[(String, String)],
    mode: ExampleMode,
) -> Vec<String> {
    let mut prompt_str = match prompt {
        Some(p) => format!("{parent}: {p}"),
        None => parent.to_string(),
    };

    if matches!(mode, ExampleMode::Descriptions | ExampleMode::Both)
        && !label_descriptions.is_empty()
    {
        for (label, desc) in label_descriptions {
            if fields.iter().any(|f| f == label) {
                prompt_str.push_str(&format!(" {DESC_TOKEN} {label}: {desc}"));
            }
        }
    }

    if matches!(mode, ExampleMode::FewShot | ExampleMode::Both) && !examples.is_empty() {
        for (input, output) in examples {
            if fields.iter().any(|f| f == output) {
                prompt_str.push_str(&format!(" {EXAMPLE_TOKEN} {input} {OUTPUT_TOKEN} {output}"));
            }
        }
    }

    let mut tokens = vec![
        "(".to_string(),
        P_TOKEN.to_string(),
        prompt_str,
        "(".to_string(),
    ];
    for field in fields {
        tokens.push(child_prefix.to_string());
        tokens.push(field.clone());
    }
    tokens.push(")".to_string());
    tokens.push(")".to_string());
    tokens
}
