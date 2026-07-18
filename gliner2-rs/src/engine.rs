//! Port of `gliner2.inference.engine.GLiNER2` — the public extraction API.
//!
//! Dropped vs. upstream: `GLiNER2.from_api` (cloud API client — explicitly
//! out of scope per the porting brief) and everything `Extractor` itself
//! already drops (training, LoRA, `quantize`/`compile`, `save_pretrained`).
//!
//! Result type: every public method returns [`ExtractResult`]
//! (`serde_json::Value`), mirroring Python's dynamically-shaped
//! `Dict[str, Any]`.

use std::collections::{HashMap, HashSet};

use candle_core::{Device, Tensor};
use serde_json::{json, Map, Value};

use crate::chunking::{self, TextChunk};
use crate::error::{GlinerError, Result};
use crate::model::extractor::Extractor;
use crate::processor::{SchemaEncoder, TaskType, TokenPooling};
use crate::schema::{
    Dtype, EntityMeta, EntityTypesArg, LabelsArg, RegexValidator, RelationMeta, RelationTypesArg,
    Schema, SchemaDoc,
};
use crate::word_splitter::CharIndexer;

pub type ExtractResult = Value;

// =============================================================================
// Options
// =============================================================================

/// Mirrors the many boolean/threshold kwargs on the Python methods.
#[derive(Debug, Clone)]
pub struct ExtractOptions {
    pub threshold: f32,
    pub include_confidence: bool,
    pub include_spans: bool,
    pub format_results: bool,
    pub max_len: Option<usize>,
    pub batch_size: usize,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            include_confidence: false,
            include_spans: false,
            format_results: true,
            max_len: None,
            batch_size: 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChunkOptions {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            chunk_size: 384,
            chunk_overlap: 64,
        }
    }
}

// =============================================================================
// Schema argument types
// =============================================================================

/// `schema: Union[Schema, Dict]`.
pub enum SchemaArg {
    Builder(Schema),
    Doc(SchemaDoc),
}

impl From<Schema> for SchemaArg {
    fn from(s: Schema) -> Self {
        SchemaArg::Builder(s)
    }
}
impl From<SchemaDoc> for SchemaArg {
    fn from(d: SchemaDoc) -> Self {
        SchemaArg::Doc(d)
    }
}

/// `schemas: Union[Schema, List[Schema], Dict, List[Dict]]`.
// `SchemaArg` (dominated by `Schema`'s metadata maps) is larger than the
// `Vec` pointer in `Many`, but this enum is only ever constructed once per
// `batch_extract` call (not per-item in a hot loop), so boxing to shrink it
// isn't worth the call-site ergonomics hit.
#[allow(clippy::large_enum_variant)]
pub enum SchemasArg {
    One(SchemaArg),
    Many(Vec<SchemaArg>),
}

impl From<Schema> for SchemasArg {
    fn from(s: Schema) -> Self {
        SchemasArg::One(SchemaArg::Builder(s))
    }
}
impl From<SchemaDoc> for SchemasArg {
    fn from(d: SchemaDoc) -> Self {
        SchemasArg::One(SchemaArg::Doc(d))
    }
}
impl From<Vec<SchemaArg>> for SchemasArg {
    fn from(v: Vec<SchemaArg>) -> Self {
        SchemasArg::Many(v)
    }
}

impl SchemasArg {
    fn resolve(self, n: usize) -> Result<Vec<SchemaArg>> {
        match self {
            SchemasArg::One(s) => Ok((0..n).map(|_| s.clone_arg()).collect()),
            SchemasArg::Many(v) => {
                if v.len() != n {
                    return Err(GlinerError::Other(format!(
                        "Schema count ({}) != text count ({n})",
                        v.len()
                    )));
                }
                Ok(v)
            }
        }
    }
}

impl SchemaArg {
    fn clone_arg(&self) -> SchemaArg {
        match self {
            SchemaArg::Builder(s) => SchemaArg::Builder(s.clone()),
            SchemaArg::Doc(d) => SchemaArg::Doc(d.clone()),
        }
    }
}

// =============================================================================
// Per-request metadata (mirrors the `metadata` dict built in `batch_extract`)
// =============================================================================

struct ExtractMetadata {
    entity_metadata: HashMap<String, EntityMeta>,
    field_metadata: HashMap<String, (Dtype, Option<f32>, Vec<RegexValidator>)>,
    field_orders: HashMap<String, Vec<String>>,
    relation_metadata: HashMap<String, RelationMeta>,
    entity_order: Vec<String>,
    relation_order: Vec<String>,
    classification_tasks: Vec<String>,
}

impl ExtractMetadata {
    fn from_schema_arg(schema: &SchemaArg) -> (SchemaDoc, Self) {
        let (doc, entity_metadata, field_metadata, field_orders, relation_metadata) = match schema {
            SchemaArg::Builder(s) => (
                s.doc().clone(),
                s.entity_metadata.clone(),
                s.field_metadata.clone(),
                s.field_orders.clone(),
                s.relation_metadata.clone(),
            ),
            SchemaArg::Doc(d) => (
                d.clone(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
            ),
        };
        let classification_tasks = doc.classifications.iter().map(|c| c.task.clone()).collect();
        let entity_order = doc.entities.clone();
        let relation_order = doc.relations.clone();
        (
            doc,
            Self {
                entity_metadata,
                field_metadata,
                field_orders,
                relation_metadata,
                entity_order,
                relation_order,
                classification_tasks,
            },
        )
    }
}

fn build_cls_fields(doc: &SchemaDoc) -> HashMap<String, Vec<String>> {
    let mut map = HashMap::new();
    for (parent, fields) in &doc.json_structures {
        for f in fields {
            if let Some(choices) = &f.choices {
                map.insert(format!("{parent}.{}", f.name), choices.clone());
            }
        }
    }
    map
}

fn normalize_text(text: &str) -> String {
    if text.is_empty() {
        return ".".to_string();
    }
    if text.ends_with(['.', '!', '?']) {
        text.to_string()
    } else {
        format!("{text}.")
    }
}

// =============================================================================
// Raw (pre-`format_results`) per-schema-block result
// =============================================================================

#[derive(Debug, Clone)]
enum RawResult {
    ClassificationSingle(String, f32),
    ClassificationMulti(Vec<(String, f32)>),
    Entities(Map<String, Value>),
    Relations(Vec<Value>),
    Structures(Vec<Map<String, Value>>),
}

fn empty_span_result(schema_name: &str, task_type: TaskType) -> RawResult {
    if schema_name == "entities" {
        RawResult::Entities(Map::new())
    } else if task_type == TaskType::Relations {
        RawResult::Relations(Vec::new())
    } else {
        RawResult::Structures(Vec::new())
    }
}

#[derive(Debug, Clone)]
struct SpanHit {
    text: String,
    confidence: f32,
    start: i64,
    end: i64,
}

fn span_hit_to_value(s: &SpanHit, include_confidence: bool, include_spans: bool) -> Value {
    match (include_spans, include_confidence) {
        (true, true) => {
            json!({"text": s.text, "confidence": s.confidence, "start": s.start, "end": s.end})
        }
        (true, false) => json!({"text": s.text, "start": s.start, "end": s.end}),
        (false, true) => json!({"text": s.text, "confidence": s.confidence}),
        (false, false) => Value::String(s.text.clone()),
    }
}

/// Port of `_find_spans`. `scores`: (text_len, max_width) with `scores[start][width]`.
fn find_spans(
    scores: &[Vec<f32>],
    threshold: f32,
    text: &str,
    indexer: &CharIndexer,
    start_map: &[usize],
    end_map: &[usize],
) -> Vec<SpanHit> {
    let text_len = scores.len();
    let mut spans = Vec::new();
    for start in 0..text_len {
        for (width, &score) in scores[start].iter().enumerate() {
            if score < threshold {
                continue;
            }
            let end = start + width + 1;
            if end > text_len {
                continue;
            }
            let char_start = start_map[start];
            let char_end = end_map[end - 1];
            let text_span = indexer.slice(text, char_start, char_end).trim();
            if !text_span.is_empty() {
                spans.push(SpanHit {
                    text: text_span.to_string(),
                    confidence: score,
                    start: char_start as i64,
                    end: char_end as i64,
                });
            }
        }
    }
    spans
}

/// Port of `_format_spans`: stable-descending-by-confidence + overlap dedup.
fn format_spans(
    mut spans: Vec<SpanHit>,
    include_confidence: bool,
    include_spans: bool,
) -> Vec<Value> {
    if spans.is_empty() {
        return Vec::new();
    }
    spans.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut selected: Vec<SpanHit> = Vec::new();
    for s in spans {
        let overlap = selected
            .iter()
            .any(|e| !(s.end <= e.start || s.start >= e.end));
        if !overlap {
            selected.push(s);
        }
    }

    selected
        .iter()
        .map(|s| span_hit_to_value(s, include_confidence, include_spans))
        .collect()
}

/// Port of `_find_choice_idx`.
fn find_choice_idx(choice: &str, tokens: &[String]) -> Option<usize> {
    let choice_lower = choice.to_lowercase();
    tokens.iter().position(|t| {
        let tl = t.to_lowercase();
        tl == choice_lower || tl.contains(&choice_lower)
    })
}

fn argmax_1d(t: &Tensor) -> Result<usize> {
    let flat = t.flatten_all()?;
    let idx = flat.argmax(0)?;
    let v: u32 = idx.to_scalar()?;
    Ok(v as usize)
}

fn argmax_index(values: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

// =============================================================================
// format_results (second pass: bucketing + text-only dedup)
// =============================================================================

/// Port of `format_results` + `_format_entity_dict` + `_format_struct`.
fn format_results(
    results: Vec<(String, RawResult)>,
    include_confidence: bool,
    requested_relations: &[String],
    classification_tasks: &[String],
) -> Value {
    let mut formatted = Map::new();
    let mut relations = Map::new();

    for (key, value) in results {
        let is_classification = classification_tasks.iter().any(|t| t == &key);
        if is_classification {
            match value {
                RawResult::ClassificationMulti(list) => {
                    let arr: Vec<Value> = if include_confidence {
                        list.into_iter()
                            .map(|(l, c)| json!({"label": l, "confidence": c}))
                            .collect()
                    } else {
                        list.into_iter().map(|(l, _)| Value::String(l)).collect()
                    };
                    formatted.insert(key, Value::Array(arr));
                }
                RawResult::ClassificationSingle(label, conf) => {
                    let v = if include_confidence {
                        json!({"label": label, "confidence": conf})
                    } else {
                        Value::String(label)
                    };
                    formatted.insert(key, v);
                }
                other => {
                    formatted.insert(key, raw_result_to_value(other));
                }
            }
            continue;
        }

        let is_relation = requested_relations.iter().any(|r| r == &key)
            || matches!(value, RawResult::Relations(_));
        if is_relation {
            let list = match value {
                RawResult::Relations(list) => list,
                _ => Vec::new(),
            };
            relations.insert(key, Value::Array(list));
            continue;
        }

        match value {
            RawResult::Entities(map) => {
                formatted.insert(key, Value::Object(format_entity_dict(map)));
            }
            RawResult::Structures(instances) => {
                let arr: Vec<Value> = instances.into_iter().map(format_struct).collect();
                formatted.insert(key, Value::Array(arr));
            }
            other => {
                formatted.insert(key, raw_result_to_value(other));
            }
        }
    }

    for rel in requested_relations {
        relations
            .entry(rel.clone())
            .or_insert(Value::Array(Vec::new()));
    }
    if !relations.is_empty() {
        formatted.insert("relation_extraction".to_string(), Value::Object(relations));
    }

    Value::Object(formatted)
}

fn text_dedup_key(item: &Value) -> Option<String> {
    match item {
        Value::Object(m) => m
            .get("text")
            .and_then(Value::as_str)
            .map(|s| s.to_lowercase()),
        Value::String(s) => Some(s.to_lowercase()),
        _ => None,
    }
}

fn is_falsy(v: &Value) -> bool {
    matches!(v, Value::Null)
        || matches!(v, Value::String(s) if s.is_empty())
        || matches!(v, Value::Object(m) if m.is_empty())
}

/// Port of `_format_entity_dict` (the reachable, non-tuple branches only —
/// see module doc comment / README for why the tuple branches are dead code
/// on the real extraction path).
fn format_entity_dict(entities: Map<String, Value>) -> Map<String, Value> {
    let mut formatted = Map::new();
    for (name, spans) in entities {
        match spans {
            Value::Array(items) => {
                let mut unique = Vec::new();
                let mut seen = HashSet::new();
                for item in items {
                    if let Some(key) = text_dedup_key(&item) {
                        if !key.is_empty() && seen.insert(key) {
                            unique.push(item);
                        }
                    }
                }
                formatted.insert(name, Value::Array(unique));
            }
            other => {
                formatted.insert(name, if is_falsy(&other) { Value::Null } else { other });
            }
        }
    }
    formatted
}

/// Port of `_format_struct`.
fn format_struct(struct_map: Map<String, Value>) -> Value {
    let mut formatted = Map::new();
    for (field, value) in struct_map {
        match value {
            Value::Array(items) => {
                let mut unique = Vec::new();
                let mut seen = HashSet::new();
                for item in items {
                    if let Some(key) = text_dedup_key(&item) {
                        if !key.is_empty() && seen.insert(key) {
                            unique.push(item);
                        }
                    }
                }
                formatted.insert(field, Value::Array(unique));
            }
            other => {
                formatted.insert(field, if is_falsy(&other) { Value::Null } else { other });
            }
        }
    }
    Value::Object(formatted)
}

/// Rust-specific JSON encoding used only when `format_results=false` — see
/// [`GLiNER2::batch_extract`] doc comment. Python's raw (pre-format) result
/// contains real tuples for classification/relations with no canonical JSON
/// shape; this picks a documented, reversible-enough encoding.
fn raw_result_to_value(r: RawResult) -> Value {
    match r {
        RawResult::ClassificationSingle(label, conf) => json!([label, conf]),
        RawResult::ClassificationMulti(list) => {
            Value::Array(list.into_iter().map(|(l, c)| json!([l, c])).collect())
        }
        RawResult::Entities(map) => {
            if map.is_empty() {
                Value::Array(Vec::new())
            } else {
                Value::Array(vec![Value::Object(map)])
            }
        }
        RawResult::Relations(list) => Value::Array(list),
        RawResult::Structures(list) => Value::Array(list.into_iter().map(Value::Object).collect()),
    }
}

fn raw_to_value(results: Vec<(String, RawResult)>) -> Value {
    let mut map = Map::new();
    for (k, v) in results {
        map.insert(k, raw_result_to_value(v));
    }
    Value::Object(map)
}

// =============================================================================
// GLiNER2
// =============================================================================

pub struct GLiNER2 {
    extractor: Extractor,
    processor: SchemaEncoder,
    device: Device,
}

impl GLiNER2 {
    /// Port of `GLiNER2.from_pretrained`, CPU device.
    pub fn from_pretrained(repo_or_dir: &str) -> Result<Self> {
        Self::from_pretrained_on(repo_or_dir, &Device::Cpu)
    }

    /// Like [`Self::from_pretrained`] but on a caller-chosen device (Python
    /// instead exposes `map_location` as a post-hoc `.to()`-style move; we
    /// load directly onto the target device).
    pub fn from_pretrained_on(repo_or_dir: &str, device: &Device) -> Result<Self> {
        let loaded = Extractor::from_pretrained(repo_or_dir, device)?;
        let token_pooling = TokenPooling::from_str_or_default(&loaded.config.token_pooling);
        let processor = SchemaEncoder::new(loaded.tokenizer, token_pooling)?;
        Ok(Self {
            extractor: loaded.extractor,
            processor,
            device: device.clone(),
        })
    }

    pub fn create_schema(&self) -> Schema {
        Schema::new()
    }

    // =========================================================================
    // Core batch extraction
    // =========================================================================

    /// Port of `batch_extract`.
    ///
    /// When `opts.format_results` is `false`, the returned JSON uses a
    /// Rust-specific encoding for what upstream represents as raw Python
    /// tuples (classification/relation results) — see `raw_result_to_value`.
    /// Prefer `format_results: true` (the default) unless you specifically
    /// need the pre-dedup/pre-bucketing shape.
    pub fn batch_extract(
        &self,
        texts: &[&str],
        schemas: SchemasArg,
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let schema_args = schemas.resolve(texts.len())?;
        let mut docs = Vec::with_capacity(texts.len());
        let mut metas = Vec::with_capacity(texts.len());
        for s in &schema_args {
            let (doc, meta) = ExtractMetadata::from_schema_arg(s);
            docs.push(doc);
            metas.push(meta);
        }

        let batch_size = opts.batch_size.max(1);
        let mut all_results = Vec::with_capacity(texts.len());
        let mut start = 0usize;
        while start < texts.len() {
            let end = (start + batch_size).min(texts.len());
            let chunk = self.extract_chunk(
                &texts[start..end],
                &docs[start..end],
                &metas[start..end],
                opts,
            )?;
            all_results.extend(chunk);
            start = end;
        }
        Ok(all_results)
    }

    fn extract_chunk(
        &self,
        texts: &[&str],
        docs: &[SchemaDoc],
        metas: &[ExtractMetadata],
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        let mut records = Vec::with_capacity(texts.len());
        for (text, doc) in texts.iter().zip(docs) {
            let normalized = normalize_text(text);
            records.push(
                self.processor
                    .transform_record(&normalized, doc, opts.max_len)?,
            );
        }
        let batch = self.processor.pad_batch(&records, &self.device)?;
        let token_embeddings = self
            .extractor
            .encode(&batch.input_ids, &batch.attention_mask)?;
        let (all_token_embs, all_schema_embs) = self
            .processor
            .extract_embeddings(&token_embeddings, &batch)?;

        let mut results = Vec::with_capacity(texts.len());
        for i in 0..batch.len() {
            let indexer = CharIndexer::new(&batch.original_texts[i]);
            let raw = self.extract_sample(
                &all_token_embs[i],
                &all_schema_embs[i],
                &batch.schema_tokens_list[i],
                &batch.task_types[i],
                &batch.text_tokens[i],
                &batch.original_texts[i],
                &indexer,
                &docs[i],
                &batch.start_mappings[i],
                &batch.end_mappings[i],
                opts.threshold,
                &metas[i],
                opts.include_confidence,
                opts.include_spans,
            )?;

            let value = if opts.format_results {
                format_results(
                    raw,
                    opts.include_confidence,
                    &metas[i].relation_order,
                    &metas[i].classification_tasks,
                )
            } else {
                raw_to_value(raw)
            };
            results.push(value);
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_sample(
        &self,
        token_embs: &Tensor,
        schema_embs: &[Tensor],
        schema_tokens_list: &[Vec<String>],
        task_types: &[TaskType],
        text_tokens: &[String],
        original_text: &str,
        indexer: &CharIndexer,
        doc: &SchemaDoc,
        start_mapping: &[usize],
        end_mapping: &[usize],
        threshold: f32,
        meta: &ExtractMetadata,
        include_confidence: bool,
        include_spans: bool,
    ) -> Result<Vec<(String, RawResult)>> {
        let has_span_task = task_types.iter().any(|t| *t != TaskType::Classifications);
        let span_info = if has_span_task && token_embs.dim(0)? > 0 {
            Some(self.extractor.compute_span_rep(token_embs)?)
        } else {
            None
        };

        let cls_fields = build_cls_fields(doc);
        let text_len = start_mapping.len();

        let mut results = Vec::with_capacity(schema_tokens_list.len());
        for i in 0..schema_tokens_list.len() {
            let schema_tokens = &schema_tokens_list[i];
            if schema_tokens.len() < 4 || schema_embs[i].dim(0)? == 0 {
                continue;
            }
            let task_type = task_types[i];
            let schema_name = schema_tokens[2]
                .split(" [DESCRIPTION] ")
                .next()
                .unwrap_or("")
                .to_string();
            let embs = &schema_embs[i];

            let entry = if task_type == TaskType::Classifications {
                self.extract_classification_result(doc, embs, schema_tokens)?
            } else {
                self.extract_span_result(
                    &schema_name,
                    task_type,
                    embs,
                    span_info.as_ref(),
                    schema_tokens,
                    text_tokens,
                    text_len,
                    original_text,
                    indexer,
                    start_mapping,
                    end_mapping,
                    threshold,
                    meta,
                    &cls_fields,
                    include_confidence,
                    include_spans,
                )?
            };
            results.push((schema_name, entry));
        }
        Ok(results)
    }

    fn extract_classification_result(
        &self,
        doc: &SchemaDoc,
        embs: &Tensor,
        schema_tokens: &[String],
    ) -> Result<RawResult> {
        let cls_config = doc
            .classifications
            .iter()
            .find(|c| schema_tokens[2].starts_with(&c.task))
            .ok_or_else(|| {
                GlinerError::Other(format!(
                    "missing classification config for {:?}",
                    schema_tokens[2]
                ))
            })?;

        let n = embs.dim(0)?;
        let cls_embeds = embs.narrow(0, 1, n - 1)?;
        let logits = self.extractor.classifier.forward(&cls_embeds)?.squeeze(1)?;

        let is_multi = cls_config.multi_label;
        let activation = cls_config.class_act.as_deref().unwrap_or("auto");
        let probs = match activation {
            "sigmoid" => candle_nn::ops::sigmoid(&logits)?,
            "softmax" => candle_nn::ops::softmax(&logits, 0)?,
            _ => {
                if is_multi {
                    candle_nn::ops::sigmoid(&logits)?
                } else {
                    candle_nn::ops::softmax(&logits, 0)?
                }
            }
        };
        let probs_vec: Vec<f32> = probs.to_vec1()?;
        let labels = &cls_config.labels;
        let cls_threshold = cls_config.cls_threshold;

        if is_multi {
            let mut chosen: Vec<(String, f32)> = labels
                .iter()
                .zip(probs_vec.iter())
                .filter(|(_, &p)| p >= cls_threshold)
                .map(|(l, &p)| (l.clone(), p))
                .collect();
            if chosen.is_empty() {
                let best = argmax_index(&probs_vec);
                chosen.push((labels[best].clone(), probs_vec[best]));
            }
            Ok(RawResult::ClassificationMulti(chosen))
        } else {
            let best = argmax_index(&probs_vec);
            Ok(RawResult::ClassificationSingle(
                labels[best].clone(),
                probs_vec[best],
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_span_result(
        &self,
        schema_name: &str,
        task_type: TaskType,
        embs: &Tensor,
        span_info: Option<&Tensor>,
        schema_tokens: &[String],
        text_tokens: &[String],
        text_len: usize,
        original_text: &str,
        indexer: &CharIndexer,
        start_mapping: &[usize],
        end_mapping: &[usize],
        threshold: f32,
        meta: &ExtractMetadata,
        cls_fields: &HashMap<String, Vec<String>>,
        include_confidence: bool,
        include_spans: bool,
    ) -> Result<RawResult> {
        let mut field_names = Vec::new();
        for j in 0..schema_tokens.len().saturating_sub(1) {
            if schema_tokens[j] == "[E]" || schema_tokens[j] == "[C]" || schema_tokens[j] == "[R]" {
                field_names.push(schema_tokens[j + 1].clone());
            }
        }
        if field_names.is_empty() {
            return Ok(empty_span_result(schema_name, task_type));
        }

        let count_logits = self.extractor.count_pred.forward(&embs.narrow(0, 0, 1)?)?;
        let pred_count = argmax_1d(&count_logits)?;
        let Some(span_info) = span_info else {
            return Ok(empty_span_result(schema_name, task_type));
        };
        if pred_count == 0 {
            return Ok(empty_span_result(schema_name, task_type));
        }

        let n = embs.dim(0)?;
        let fields_emb = embs.narrow(0, 1, n - 1)?;
        let struct_proj = self
            .extractor
            .count_embed
            .forward(&fields_emb, pred_count)?; // (pred_count, M, D)

        let (l, w, d) = span_info.dims3()?;
        let (b, m, _) = struct_proj.dims3()?;
        let span_rep_flat = span_info.reshape((l * w, d))?;
        let struct_proj_flat = struct_proj.reshape((b * m, d))?;
        let scores_flat = struct_proj_flat.matmul(&span_rep_flat.t()?.contiguous()?)?; // (b*m, l*w)
        let span_scores = candle_nn::ops::sigmoid(&scores_flat)?.reshape((b, m, l, w))?;

        if schema_name == "entities" {
            let map = self.extract_entities_field(
                &field_names,
                &span_scores,
                text_len,
                original_text,
                indexer,
                start_mapping,
                end_mapping,
                threshold,
                meta,
                include_confidence,
                include_spans,
            )?;
            Ok(RawResult::Entities(map))
        } else if task_type == TaskType::Relations {
            let rel_threshold = meta
                .relation_metadata
                .get(schema_name)
                .and_then(|r| r.threshold);
            let list = self.extract_relations_field(
                &field_names,
                &span_scores,
                pred_count,
                text_len,
                original_text,
                indexer,
                start_mapping,
                end_mapping,
                threshold,
                rel_threshold,
                include_confidence,
                include_spans,
            )?;
            Ok(RawResult::Relations(list))
        } else {
            let prefix_len = text_tokens.len() - text_len;
            let instances = self.extract_structures(
                schema_name,
                &field_names,
                &span_scores,
                pred_count,
                text_tokens,
                prefix_len,
                text_len,
                original_text,
                indexer,
                start_mapping,
                end_mapping,
                threshold,
                meta,
                cls_fields,
                include_confidence,
                include_spans,
            )?;
            Ok(RawResult::Structures(instances))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_entities_field(
        &self,
        entity_names: &[String],
        span_scores: &Tensor, // (pred_count, M, L_total, W)
        text_len: usize,
        text: &str,
        indexer: &CharIndexer,
        start_map: &[usize],
        end_map: &[usize],
        threshold: f32,
        meta: &ExtractMetadata,
        include_confidence: bool,
        include_spans: bool,
    ) -> Result<Map<String, Value>> {
        let l_total = span_scores.dim(2)?;
        let scores_full =
            span_scores
                .narrow(0, 0, 1)?
                .squeeze(0)?
                .narrow(1, l_total - text_len, text_len)?; // (M, text_len, W)
        let scores_vec: Vec<Vec<Vec<f32>>> = scores_full.to_vec3()?;

        let order: Vec<String> = if meta.entity_order.is_empty() {
            entity_names.to_vec()
        } else {
            meta.entity_order.clone()
        };

        let mut entity_results = Map::new();
        for name in &order {
            let Some(idx) = entity_names.iter().position(|n| n == name) else {
                continue;
            };
            let field_meta = meta.entity_metadata.get(name);
            let ent_threshold = field_meta.and_then(|m| m.threshold).unwrap_or(threshold);
            let dtype = field_meta.map(|m| m.dtype).unwrap_or(Dtype::List);

            let spans = find_spans(
                &scores_vec[idx],
                ent_threshold,
                text,
                indexer,
                start_map,
                end_map,
            );

            if dtype == Dtype::List {
                entity_results.insert(
                    name.clone(),
                    Value::Array(format_spans(spans, include_confidence, include_spans)),
                );
            } else if let Some(first) = spans.first() {
                entity_results.insert(
                    name.clone(),
                    span_hit_to_value(first, include_confidence, include_spans),
                );
            } else if !include_spans && !include_confidence {
                entity_results.insert(name.clone(), Value::String(String::new()));
            } else {
                entity_results.insert(name.clone(), Value::Null);
            }
        }
        Ok(entity_results)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_relations_field(
        &self,
        field_names: &[String],
        span_scores: &Tensor,
        count: usize,
        text_len: usize,
        text: &str,
        indexer: &CharIndexer,
        start_map: &[usize],
        end_map: &[usize],
        threshold: f32,
        rel_threshold_override: Option<f32>,
        include_confidence: bool,
        include_spans: bool,
    ) -> Result<Vec<Value>> {
        let rel_threshold = rel_threshold_override.unwrap_or(threshold);
        let l_total = span_scores.dim(2)?;

        let mut instances = Vec::new();
        for inst in 0..count {
            let scores = span_scores.narrow(0, inst, 1)?.squeeze(0)?.narrow(
                1,
                l_total - text_len,
                text_len,
            )?; // (M, text_len, W)
            let scores_vec: Vec<Vec<Vec<f32>>> = scores.to_vec3()?;

            let mut values: Vec<Option<SpanHit>> = Vec::with_capacity(2);
            for fname in ["head", "tail"] {
                match field_names.iter().position(|f| f == fname) {
                    Some(fidx) => {
                        let spans = find_spans(
                            &scores_vec[fidx],
                            rel_threshold,
                            text,
                            indexer,
                            start_map,
                            end_map,
                        );
                        values.push(spans.into_iter().next());
                    }
                    None => values.push(None),
                }
            }

            if let (Some(head), Some(tail)) = (values[0].clone(), values[1].clone()) {
                let inst_value = if !include_spans && !include_confidence {
                    Value::Array(vec![
                        Value::String(head.text.clone()),
                        Value::String(tail.text.clone()),
                    ])
                } else {
                    json!({
                        "head": span_hit_to_value(&head, include_confidence, include_spans),
                        "tail": span_hit_to_value(&tail, include_confidence, include_spans),
                    })
                };
                instances.push(inst_value);
            }
        }
        Ok(instances)
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_structures(
        &self,
        struct_name: &str,
        field_names: &[String],
        span_scores: &Tensor,
        count: usize,
        text_tokens: &[String],
        prefix_len: usize,
        text_len: usize,
        text: &str,
        indexer: &CharIndexer,
        start_map: &[usize],
        end_map: &[usize],
        threshold: f32,
        meta: &ExtractMetadata,
        cls_fields: &HashMap<String, Vec<String>>,
        include_confidence: bool,
        include_spans: bool,
    ) -> Result<Vec<Map<String, Value>>> {
        let l_total = span_scores.dim(2)?;
        let ordered_fields = meta
            .field_orders
            .get(struct_name)
            .cloned()
            .unwrap_or_else(|| field_names.to_vec());
        let prefix_tokens = &text_tokens[0..prefix_len];

        let mut instances = Vec::new();
        for inst in 0..count {
            let inst_scores = span_scores.narrow(0, inst, 1)?.squeeze(0)?; // (M, L_total, W)
            let mut instance = Map::new();

            for fname in &ordered_fields {
                let Some(fidx) = field_names.iter().position(|f| f == fname) else {
                    continue;
                };
                let field_key = format!("{struct_name}.{fname}");
                let (field_dtype, field_threshold_override, validators) = meta
                    .field_metadata
                    .get(&field_key)
                    .cloned()
                    .unwrap_or((Dtype::List, None, Vec::new()));
                let field_threshold = field_threshold_override.unwrap_or(threshold);

                if let Some(choices) = cls_fields.get(&field_key) {
                    let prefix_scores_2d: Vec<Vec<f32>> = inst_scores
                        .narrow(0, fidx, 1)?
                        .squeeze(0)?
                        .narrow(0, 0, prefix_len)?
                        .to_vec2()?;

                    if field_dtype == Dtype::List {
                        let mut selected = Vec::new();
                        let mut seen = HashSet::new();
                        for choice in choices {
                            if seen.contains(choice) {
                                continue;
                            }
                            if let Some(idx) = find_choice_idx(choice, prefix_tokens) {
                                if idx < prefix_scores_2d.len() {
                                    let score = prefix_scores_2d[idx][0];
                                    if score >= field_threshold {
                                        if include_confidence {
                                            selected
                                                .push(json!({"text": choice, "confidence": score}));
                                        } else {
                                            selected.push(Value::String(choice.clone()));
                                        }
                                        seen.insert(choice.clone());
                                    }
                                }
                            }
                        }
                        instance.insert(fname.clone(), Value::Array(selected));
                    } else {
                        let mut best: Option<(&String, f32)> = None;
                        for choice in choices {
                            if let Some(idx) = find_choice_idx(choice, prefix_tokens) {
                                if idx < prefix_scores_2d.len() {
                                    let score = prefix_scores_2d[idx][0];
                                    if best.map(|(_, bs)| score > bs).unwrap_or(true) {
                                        best = Some((choice, score));
                                    }
                                }
                            }
                        }
                        match best {
                            Some((choice, score)) if score >= field_threshold => {
                                let v = if include_confidence {
                                    json!({"text": choice, "confidence": score})
                                } else {
                                    Value::String(choice.clone())
                                };
                                instance.insert(fname.clone(), v);
                            }
                            _ => {
                                instance.insert(fname.clone(), Value::Null);
                            }
                        }
                    }
                } else {
                    let field_scores_2d: Vec<Vec<f32>> = inst_scores
                        .narrow(0, fidx, 1)?
                        .squeeze(0)?
                        .narrow(0, l_total - text_len, text_len)?
                        .to_vec2()?;
                    let mut spans = find_spans(
                        &field_scores_2d,
                        field_threshold,
                        text,
                        indexer,
                        start_map,
                        end_map,
                    );
                    if !validators.is_empty() {
                        spans.retain(|s| validators.iter().all(|v| v.validate(&s.text)));
                    }

                    if field_dtype == Dtype::List {
                        instance.insert(
                            fname.clone(),
                            Value::Array(format_spans(spans, include_confidence, include_spans)),
                        );
                    } else if let Some(first) = spans.first() {
                        instance.insert(
                            fname.clone(),
                            span_hit_to_value(first, include_confidence, include_spans),
                        );
                    } else {
                        instance.insert(fname.clone(), Value::Null);
                    }
                }
            }

            let has_content = instance.values().any(|v| {
                !matches!(v, Value::Null) && !matches!(v, Value::Array(a) if a.is_empty())
            });
            if has_content {
                instances.push(instance);
            }
        }
        Ok(instances)
    }

    // =========================================================================
    // Convenience wrappers (route through batch_extract)
    // =========================================================================

    pub fn extract(
        &self,
        text: &str,
        schema: impl Into<SchemaArg>,
        opts: &ExtractOptions,
    ) -> Result<ExtractResult> {
        let mut r = self.batch_extract(&[text], SchemasArg::One(schema.into()), opts)?;
        Ok(r.remove(0))
    }

    pub fn extract_entities(
        &self,
        text: &str,
        entity_types: EntityTypesArg,
        opts: &ExtractOptions,
    ) -> Result<ExtractResult> {
        let mut schema = self.create_schema();
        schema.entities(entity_types);
        self.extract(text, schema, opts)
    }

    pub fn batch_extract_entities(
        &self,
        texts: &[&str],
        entity_types: EntityTypesArg,
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        let mut schema = self.create_schema();
        schema.entities(entity_types);
        self.batch_extract(texts, SchemasArg::One(SchemaArg::Builder(schema)), opts)
    }

    pub fn classify_text(
        &self,
        text: &str,
        tasks: ClassificationTasks,
        opts: &ExtractOptions,
    ) -> Result<ExtractResult> {
        let schema = build_classification_schema(self.create_schema(), tasks);
        self.extract(text, schema, opts)
    }

    pub fn batch_classify_text(
        &self,
        texts: &[&str],
        tasks: ClassificationTasks,
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        let schema = build_classification_schema(self.create_schema(), tasks);
        self.batch_extract(texts, SchemasArg::One(SchemaArg::Builder(schema)), opts)
    }

    pub fn extract_json(
        &self,
        text: &str,
        structures: JsonStructures,
        opts: &ExtractOptions,
    ) -> Result<ExtractResult> {
        let schema = build_json_schema(self.create_schema(), structures)?;
        self.extract(text, schema, opts)
    }

    pub fn batch_extract_json(
        &self,
        texts: &[&str],
        structures: JsonStructures,
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        let schema = build_json_schema(self.create_schema(), structures)?;
        self.batch_extract(texts, SchemasArg::One(SchemaArg::Builder(schema)), opts)
    }

    pub fn extract_relations(
        &self,
        text: &str,
        relation_types: RelationTypesArg,
        opts: &ExtractOptions,
    ) -> Result<ExtractResult> {
        let mut schema = self.create_schema();
        schema.relations(relation_types, None);
        self.extract(text, schema, opts)
    }

    pub fn batch_extract_relations(
        &self,
        texts: &[&str],
        relation_types: RelationTypesArg,
        opts: &ExtractOptions,
    ) -> Result<Vec<ExtractResult>> {
        let mut schema = self.create_schema();
        schema.relations(relation_types, None);
        self.batch_extract(texts, SchemasArg::One(SchemaArg::Builder(schema)), opts)
    }

    // =========================================================================
    // Long-document extraction
    // =========================================================================

    pub fn extract_long(
        &self,
        text: &str,
        schema: impl Into<SchemaArg>,
        opts: &ExtractOptions,
        chunk: &ChunkOptions,
    ) -> Result<ExtractResult> {
        let mut r =
            self.batch_extract_long(&[text], SchemasArg::One(schema.into()), opts, chunk)?;
        Ok(r.remove(0))
    }

    pub fn extract_entities_long(
        &self,
        text: &str,
        entity_types: EntityTypesArg,
        opts: &ExtractOptions,
        chunk: &ChunkOptions,
    ) -> Result<ExtractResult> {
        let mut schema = self.create_schema();
        schema.entities(entity_types);
        self.extract_long(text, schema, opts, chunk)
    }

    pub fn batch_extract_entities_long(
        &self,
        texts: &[&str],
        entity_types: EntityTypesArg,
        opts: &ExtractOptions,
        chunk: &ChunkOptions,
    ) -> Result<Vec<ExtractResult>> {
        let mut schema = self.create_schema();
        schema.entities(entity_types);
        self.batch_extract_long(
            texts,
            SchemasArg::One(SchemaArg::Builder(schema)),
            opts,
            chunk,
        )
    }

    /// Port of `batch_extract_long`. Requires `opts.format_results == true`
    /// (matches upstream's `ValueError` guard).
    pub fn batch_extract_long(
        &self,
        texts: &[&str],
        schemas: SchemasArg,
        opts: &ExtractOptions,
        chunk: &ChunkOptions,
    ) -> Result<Vec<ExtractResult>> {
        if !opts.format_results {
            return Err(GlinerError::Other(
                "batch_extract_long currently requires format_results=true".into(),
            ));
        }
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        let schema_args = schemas.resolve(texts.len())?;

        let mut all_chunk_texts: Vec<String> = Vec::new();
        let mut all_chunk_schema_idx: Vec<usize> = Vec::new();
        let mut doc_chunks: Vec<Vec<TextChunk>> = Vec::with_capacity(texts.len());

        for (doc_idx, text) in texts.iter().enumerate() {
            let chunks =
                chunking::split_text_into_chunks(text, chunk.chunk_size, chunk.chunk_overlap)?;
            for c in &chunks {
                all_chunk_texts.push(c.text.clone());
                all_chunk_schema_idx.push(doc_idx);
            }
            doc_chunks.push(chunks);
        }

        let chunk_texts_refs: Vec<&str> = all_chunk_texts.iter().map(|s| s.as_str()).collect();
        let chunk_schemas: Vec<SchemaArg> = all_chunk_schema_idx
            .iter()
            .map(|&i| schema_args[i].clone_arg())
            .collect();

        let chunk_opts = ExtractOptions {
            threshold: opts.threshold,
            include_confidence: true,
            include_spans: true,
            format_results: true,
            max_len: Some(chunk.chunk_size),
            batch_size: opts.batch_size,
        };

        let chunk_results = self.batch_extract(
            &chunk_texts_refs,
            SchemasArg::Many(chunk_schemas),
            &chunk_opts,
        )?;

        let mut merged_results = Vec::with_capacity(texts.len());
        let mut offset = 0usize;
        for (text, chunks) in texts.iter().zip(&doc_chunks) {
            let count = chunks.len();
            let results_for_doc = &chunk_results[offset..offset + count];
            merged_results.push(chunking::merge_chunk_results(
                text,
                chunks,
                results_for_doc,
                opts.include_confidence,
                opts.include_spans,
            )?);
            offset += count;
        }

        Ok(merged_results)
    }
}

// =============================================================================
// classify_text / extract_json input helpers
// =============================================================================

pub enum ClassificationSpec {
    Labels(Vec<String>),
    WithConfig {
        labels: LabelsArg,
        multi_label: bool,
        cls_threshold: f32,
    },
}

pub type ClassificationTasks = Vec<(String, ClassificationSpec)>;

fn build_classification_schema(mut schema: Schema, tasks: ClassificationTasks) -> Schema {
    for (name, spec) in tasks {
        match spec {
            ClassificationSpec::Labels(labels) => {
                schema.classification(name, LabelsArg::Names(labels), false, 0.5);
            }
            ClassificationSpec::WithConfig {
                labels,
                multi_label,
                cls_threshold,
            } => {
                schema.classification(name, labels, multi_label, cls_threshold);
            }
        }
    }
    schema
}

/// `spec: "name::dtype::choices::description"`, e.g.
/// `"dietary::[vegetarian|vegan]::list::Dietary restrictions"`. Port of
/// `_parse_field_spec`'s string-format branch.
pub enum FieldSpec {
    Simple(String),
    Explicit {
        name: String,
        dtype: crate::schema::Dtype,
        choices: Option<Vec<String>>,
        description: Option<String>,
    },
}

pub type JsonStructures = Vec<(String, Vec<FieldSpec>)>;

fn parse_field_spec(spec: &str) -> (String, Dtype, Option<Vec<String>>, Option<String>) {
    let mut parts = spec.split("::");
    let name = parts.next().unwrap_or("").to_string();
    let mut dtype = Dtype::List;
    let mut dtype_explicit = false;
    let mut choices = None;
    let mut description = None;

    for part in parts {
        if part == "str" {
            dtype = Dtype::Str;
            dtype_explicit = true;
        } else if part == "list" {
            dtype = Dtype::List;
            dtype_explicit = true;
        } else if part.starts_with('[') && part.ends_with(']') {
            let inner = &part[1..part.len() - 1];
            choices = Some(inner.split('|').map(|c| c.trim().to_string()).collect());
            if !dtype_explicit {
                dtype = Dtype::Str;
            }
        } else {
            description = Some(part.to_string());
        }
    }

    (name, dtype, choices, description)
}

fn build_json_schema(mut schema: Schema, structures: JsonStructures) -> Result<Schema> {
    use crate::schema::{FieldOptions, StructureBuilder};

    for (parent, fields) in structures {
        let mut builder = StructureBuilder::new(parent);
        for spec in fields {
            let (name, dtype, choices, description) = match spec {
                FieldSpec::Simple(s) => parse_field_spec(&s),
                FieldSpec::Explicit {
                    name,
                    dtype,
                    choices,
                    description,
                } => (name, dtype, choices, description),
            };
            let mut opts = FieldOptions::default().with_dtype(dtype);
            if let Some(c) = choices {
                opts = opts.with_choices(c);
            }
            if let Some(d) = description {
                opts = opts.with_description(d);
            }
            builder = builder.field(name, opts);
        }
        schema.add_structure(builder);
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    //! Cross-checked against the real upstream `gliner2.inference.engine.GLiNER2`
    //! (torch/transformers/peft installed in the verification sandbox
    //! specifically for this). These methods don't touch model weights, so
    //! they're exercised via `object.__new__(GLiNER2)` (no `__init__`) and
    //! called directly with hand-built inputs — see comments per test for
    //! the exact python invocation used to freeze expected output.
    use super::*;
    use serde_json::json;

    fn indexer_for(text: &str) -> CharIndexer {
        CharIndexer::new(text)
    }

    #[test]
    fn format_spans_sorts_by_confidence_and_drops_overlaps() {
        // python: g._format_spans([
        //   ("Apple", 0.7, 0, 5), ("Apple Inc", 0.9, 0, 9),
        //   ("Google", 0.6, 20, 26), ("Google", 0.8, 20, 26),
        // ], include_confidence, include_spans)
        let spans = vec![
            SpanHit {
                text: "Apple".into(),
                confidence: 0.7,
                start: 0,
                end: 5,
            },
            SpanHit {
                text: "Apple Inc".into(),
                confidence: 0.9,
                start: 0,
                end: 9,
            },
            SpanHit {
                text: "Google".into(),
                confidence: 0.6,
                start: 20,
                end: 26,
            },
            SpanHit {
                text: "Google".into(),
                confidence: 0.8,
                start: 20,
                end: 26,
            },
        ];

        let both = format_spans(spans.clone(), true, true);
        assert_eq!(
            both,
            vec![
                json!({"text": "Apple Inc", "confidence": 0.9_f32, "start": 0, "end": 9}),
                json!({"text": "Google", "confidence": 0.8_f32, "start": 20, "end": 26}),
            ]
        );

        let text_only = format_spans(spans.clone(), false, false);
        assert_eq!(text_only, vec![json!("Apple Inc"), json!("Google")]);

        let conf_only = format_spans(spans.clone(), true, false);
        assert_eq!(
            conf_only,
            vec![
                json!({"text": "Apple Inc", "confidence": 0.9_f32}),
                json!({"text": "Google", "confidence": 0.8_f32})
            ]
        );

        let spans_only = format_spans(spans, false, true);
        assert_eq!(
            spans_only,
            vec![
                json!({"text": "Apple Inc", "start": 0, "end": 9}),
                json!({"text": "Google", "start": 20, "end": 26}),
            ]
        );

        assert_eq!(format_spans(Vec::new(), true, true), Vec::<Value>::new());
    }

    #[test]
    fn find_spans_matches_python_oracle() {
        // python: g._find_spans(torch.tensor([[0.9,0.1],[0.2,0.95],[0.6,0.05]]), 0.5, 3, text, start_map, end_map)
        let scores = vec![vec![0.9, 0.1], vec![0.2, 0.95], vec![0.6, 0.05]];
        let text = "hello world foo";
        let indexer = indexer_for(text);
        let start_map = [0usize, 6, 12];
        let end_map = [5usize, 11, 15];

        let found = find_spans(&scores, 0.5, text, &indexer, &start_map, &end_map);
        let got: Vec<(String, f32, i64, i64)> = found
            .into_iter()
            .map(|s| (s.text, s.confidence, s.start, s.end))
            .collect();
        assert_eq!(
            got,
            vec![
                ("hello".to_string(), 0.9, 0, 5),
                ("world foo".to_string(), 0.95, 6, 15),
                ("foo".to_string(), 0.6, 12, 15),
            ]
        );
    }

    #[test]
    fn find_spans_excludes_out_of_bound_widths() {
        // python: g._find_spans(torch.tensor([[0.1,0.1],[0.1,0.99],[0.99,0.99]]), 0.5, 3, text, start_map, end_map)
        // -> only ("world foo",0.99,6,15) and ("foo",0.99,12,15); the width=1 span
        // starting at position 2 would run past text_len and must be dropped.
        let scores = vec![vec![0.1, 0.1], vec![0.1, 0.99], vec![0.99, 0.99]];
        let text = "hello world foo";
        let indexer = indexer_for(text);
        let start_map = [0usize, 6, 12];
        let end_map = [5usize, 11, 15];

        let found = find_spans(&scores, 0.5, text, &indexer, &start_map, &end_map);
        let got: Vec<(String, f32, i64, i64)> = found
            .into_iter()
            .map(|s| (s.text, s.confidence, s.start, s.end))
            .collect();
        assert_eq!(
            got,
            vec![
                ("world foo".to_string(), 0.99, 6, 15),
                ("foo".to_string(), 0.99, 12, 15)
            ]
        );
    }

    #[test]
    fn find_choice_idx_matches_python_oracle() {
        // python: g._find_choice_idx("indoor"/"nonexistent"/"resta", tokens)
        let tokens: Vec<String> = [
            "(",
            "restaurant:",
            "seating",
            "(",
            "indoor",
            "|",
            "outdoor",
            ")",
            ")",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(find_choice_idx("indoor", &tokens), Some(4));
        assert_eq!(find_choice_idx("nonexistent", &tokens), None);
        // substring match against "restaurant:"
        assert_eq!(find_choice_idx("resta", &tokens), Some(1));
    }

    #[test]
    fn format_entity_dict_dedupes_by_text_only_dropping_distinct_positions() {
        // python: g._format_entity_dict({...}, True) — documents the (bug-compatible)
        // upstream behavior: two DIFFERENT positions of the same entity text collapse
        // to one when routed through the real dict-shaped pipeline (format_results=True).
        let mut entities = Map::new();
        entities.insert(
            "person".to_string(),
            json!([
                {"text": "John", "confidence": 0.99, "start": 11, "end": 15},
                {"text": "John", "confidence": 0.98, "start": 35, "end": 39}
            ]),
        );
        entities.insert(
            "company".to_string(),
            json!([{"text": "Apple", "confidence": 0.9, "start": 0, "end": 5}]),
        );

        let formatted = format_entity_dict(entities);
        assert_eq!(
            formatted.get("person").unwrap(),
            &json!([{"text": "John", "confidence": 0.99, "start": 11, "end": 15}])
        );
        assert_eq!(
            formatted.get("company").unwrap(),
            &json!([{"text": "Apple", "confidence": 0.9, "start": 0, "end": 5}])
        );
    }

    #[test]
    fn format_entity_dict_string_shaped_dedupes_case_insensitively() {
        // python: g._format_entity_dict({"person": ["John","john","Bob"]}, False)
        let mut entities = Map::new();
        entities.insert("person".to_string(), json!(["John", "john", "Bob"]));
        let formatted = format_entity_dict(entities);
        assert_eq!(formatted.get("person").unwrap(), &json!(["John", "Bob"]));
    }

    #[test]
    fn format_entity_dict_single_dtype_falsy_becomes_null() {
        // python: g._format_entity_dict({"person": {...}, "missing": None, "empty": ""}, True)
        let mut entities = Map::new();
        entities.insert(
            "person".to_string(),
            json!({"text": "John", "confidence": 0.9}),
        );
        entities.insert("missing".to_string(), Value::Null);
        entities.insert("empty".to_string(), json!(""));
        let formatted = format_entity_dict(entities);
        assert_eq!(
            formatted.get("person").unwrap(),
            &json!({"text": "John", "confidence": 0.9})
        );
        assert_eq!(formatted.get("missing").unwrap(), &Value::Null);
        assert_eq!(formatted.get("empty").unwrap(), &Value::Null);
    }

    #[test]
    fn format_struct_matches_python_oracle() {
        // python: g._format_struct({"name": [{"text":"Bob"},{"text":"bob"},{"text":"Alice"}], "price":"cheap", "empty_field":None}, False)
        let mut s = Map::new();
        s.insert(
            "name".to_string(),
            json!([{"text": "Bob"}, {"text": "bob"}, {"text": "Alice"}]),
        );
        s.insert("price".to_string(), json!("cheap"));
        s.insert("empty_field".to_string(), Value::Null);
        let formatted = format_struct(s);
        assert_eq!(
            formatted,
            json!({"name": [{"text": "Bob"}, {"text": "Alice"}], "price": "cheap", "empty_field": null})
        );
    }

    #[test]
    fn format_results_routes_entities_classification_and_relations() {
        // python:
        //   results = {
        //     "entities": {"person": [{"text":"John","confidence":0.9,"start":0,"end":4}], "company": []},
        //     "sentiment": ("positive", 0.8),
        //     "works_for": [("Tim","Apple"), ("Bob","Google")],
        //   }
        //   g.format_results(results, True, ["works_for"], ["sentiment"])
        let mut entities = Map::new();
        entities.insert(
            "person".to_string(),
            json!([{"text": "John", "confidence": 0.9, "start": 0, "end": 4}]),
        );
        entities.insert("company".to_string(), json!([]));

        let results = vec![
            ("entities".to_string(), RawResult::Entities(entities)),
            (
                "sentiment".to_string(),
                RawResult::ClassificationSingle("positive".to_string(), 0.8_f32),
            ),
            (
                "works_for".to_string(),
                RawResult::Relations(vec![json!(["Tim", "Apple"]), json!(["Bob", "Google"])]),
            ),
        ];

        let formatted = format_results(
            results.clone(),
            true,
            &["works_for".to_string()],
            &["sentiment".to_string()],
        );
        assert_eq!(
            formatted,
            json!({
                "entities": {"person": [{"text": "John", "confidence": 0.9, "start": 0, "end": 4}], "company": []},
                "sentiment": {"label": "positive", "confidence": 0.8_f32},
                "relation_extraction": {"works_for": [["Tim", "Apple"], ["Bob", "Google"]]}
            })
        );

        let formatted_noconf = format_results(
            results,
            false,
            &["works_for".to_string()],
            &["sentiment".to_string()],
        );
        assert_eq!(
            formatted_noconf,
            json!({
                "entities": {"person": [{"text": "John", "confidence": 0.9, "start": 0, "end": 4}], "company": []},
                "sentiment": "positive",
                "relation_extraction": {"works_for": [["Tim", "Apple"], ["Bob", "Google"]]}
            })
        );
    }

    #[test]
    fn format_results_multi_label_classification() {
        // python: g.format_results({"topic": [("sports",0.7), ("politics",0.3)]}, True, [], ["topic"])
        let results = vec![(
            "topic".to_string(),
            RawResult::ClassificationMulti(vec![
                ("sports".to_string(), 0.7_f32),
                ("politics".to_string(), 0.3_f32),
            ]),
        )];
        let formatted = format_results(results, true, &[], &["topic".to_string()]);
        assert_eq!(
            formatted,
            json!({"topic": [{"label": "sports", "confidence": 0.7_f32}, {"label": "politics", "confidence": 0.3_f32}]})
        );
    }

    #[test]
    fn format_results_includes_empty_requested_relation() {
        // python: g.format_results({}, True, ["knows"], [])
        let formatted = format_results(Vec::new(), true, &["knows".to_string()], &[]);
        assert_eq!(formatted, json!({"relation_extraction": {"knows": []}}));
    }

    #[test]
    fn format_results_structures_list() {
        // python: g.format_results({"restaurant": [{"name":"Cafe","seating":["indoor"]}, {"name":None,"seating":[]}]}, False, [], [])
        let mut inst1 = Map::new();
        inst1.insert("name".to_string(), json!("Cafe"));
        inst1.insert("seating".to_string(), json!(["indoor"]));
        let mut inst2 = Map::new();
        inst2.insert("name".to_string(), Value::Null);
        inst2.insert("seating".to_string(), json!([]));

        let results = vec![(
            "restaurant".to_string(),
            RawResult::Structures(vec![inst1, inst2]),
        )];
        let formatted = format_results(results, false, &[], &[]);
        assert_eq!(
            formatted,
            json!({"restaurant": [{"name": "Cafe", "seating": ["indoor"]}, {"name": null, "seating": []}]})
        );
    }

    #[test]
    fn parse_field_spec_variants() {
        assert_eq!(
            parse_field_spec("restaurant::str::Restaurant name"),
            (
                "restaurant".to_string(),
                Dtype::Str,
                None,
                Some("Restaurant name".to_string())
            )
        );
        assert_eq!(
            parse_field_spec("seating::[indoor|outdoor]::Seating preference"),
            (
                "seating".to_string(),
                Dtype::Str,
                Some(vec!["indoor".to_string(), "outdoor".to_string()]),
                Some("Seating preference".to_string())
            )
        );
        assert_eq!(
            parse_field_spec(
                "dietary::[vegetarian|vegan|gluten-free|none]::list::Dietary restrictions"
            ),
            (
                "dietary".to_string(),
                Dtype::List,
                Some(vec![
                    "vegetarian".to_string(),
                    "vegan".to_string(),
                    "gluten-free".to_string(),
                    "none".to_string()
                ]),
                Some("Dietary restrictions".to_string())
            )
        );
        assert_eq!(
            parse_field_spec("plainfield"),
            ("plainfield".to_string(), Dtype::List, None, None)
        );
    }
}
