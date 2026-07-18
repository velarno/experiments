//! Port of `gliner2.inference.chunking` — long-document chunk splitting and
//! result merging. Extraction results are represented as `serde_json::Value`
//! throughout this crate (mirroring Python's dynamically-shaped
//! `Dict[str, Any]`), so this module operates directly on `Value`.

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::error::{GlinerError, Result};
use crate::word_splitter::{self, CharIndexer};

/// A chunk of text with offsets (char-based, Python-`len()`-compatible) into
/// the original document.
#[derive(Debug, Clone)]
pub struct TextChunk {
    pub text: String,
    pub start_char: usize,
    pub end_char: usize,
    pub start_word: usize,
    pub end_word: usize,
}

/// Split `text` into overlapping word windows. Port of
/// `split_text_into_chunks`.
pub fn split_text_into_chunks(
    text: &str,
    chunk_size: usize,
    chunk_overlap: usize,
) -> Result<Vec<TextChunk>> {
    if chunk_size == 0 {
        return Err(GlinerError::Other(
            "chunk_size must be greater than 0".into(),
        ));
    }
    if chunk_overlap >= chunk_size {
        return Err(GlinerError::Other(
            "chunk_overlap must be smaller than chunk_size".into(),
        ));
    }

    let tokens = word_splitter::split(text, true);
    let indexer = CharIndexer::new(text);

    if tokens.is_empty() {
        return Ok(vec![TextChunk {
            text: text.to_string(),
            start_char: 0,
            end_char: indexer.char_len(),
            start_word: 0,
            end_word: 0,
        }]);
    }

    let mut chunks = Vec::new();
    let step = chunk_size - chunk_overlap;
    let mut start_word = 0usize;
    let n = tokens.len();

    loop {
        let end_word = (start_word + chunk_size).min(n);
        let start_char = tokens[start_word].start;
        let end_char = tokens[end_word - 1].end;
        chunks.push(TextChunk {
            text: indexer.slice(text, start_char, end_char).to_string(),
            start_char,
            end_char,
            start_word,
            end_word,
        });
        if end_word == n {
            break;
        }
        start_word += step;
    }

    Ok(chunks)
}

/// Merge formatted extraction results from one document's chunks. Port of
/// `merge_chunk_results`.
pub fn merge_chunk_results(
    original_text: &str,
    chunks: &[TextChunk],
    chunk_results: &[Value],
    include_confidence: bool,
    include_spans: bool,
) -> Result<Value> {
    if chunks.len() != chunk_results.len() {
        return Err(GlinerError::Other(
            "chunks and chunk_results must have the same length".into(),
        ));
    }

    let indexer = CharIndexer::new(original_text);
    let remapped: Vec<Value> = chunks
        .iter()
        .zip(chunk_results)
        .map(|(chunk, result)| remap_result_spans(result, original_text, &indexer, chunk))
        .collect();

    let merged = merge_result_dicts(&remapped);
    Ok(strip_span_metadata(
        &merged,
        include_confidence,
        include_spans,
    ))
}

// =============================================================================
// Span remapping
// =============================================================================

fn remap_result_spans(
    result: &Value,
    original_text: &str,
    indexer: &CharIndexer,
    chunk: &TextChunk,
) -> Value {
    match result {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| remap_result_spans(item, original_text, indexer, chunk))
                .collect(),
        ),
        Value::Object(map) => {
            let mut remapped = Map::new();
            for (k, v) in map {
                remapped.insert(
                    k.clone(),
                    remap_result_spans(v, original_text, indexer, chunk),
                );
            }
            if is_span_dict(&remapped) {
                let start = as_i64(&remapped["start"]) + chunk.start_char as i64;
                let end = as_i64(&remapped["end"]) + chunk.start_char as i64;
                remapped.insert("start".into(), Value::from(start));
                remapped.insert("end".into(), Value::from(end));
                if start >= 0 && end >= start && (end as usize) <= indexer.char_len() {
                    let text = indexer.slice(original_text, start as usize, end as usize);
                    remapped.insert("text".into(), Value::String(text.to_string()));
                }
            }
            Value::Object(remapped)
        }
        other => other.clone(),
    }
}

// =============================================================================
// Result-dict merging
// =============================================================================

fn merge_result_dicts(results: &[Value]) -> Value {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    for r in results {
        if let Value::Object(m) = r {
            for k in m.keys() {
                if seen.insert(k.clone()) {
                    keys.push(k.clone());
                }
            }
        }
    }

    let mut merged = Map::new();
    for key in keys {
        let values: Vec<&Value> = results
            .iter()
            .filter_map(|r| r.as_object().and_then(|m| m.get(&key)))
            .collect();
        let merged_value = if key == "entities" {
            merge_entity_maps(&values)
        } else if key == "relation_extraction" {
            merge_relation_maps(&values)
        } else {
            merge_values(&values)
        };
        merged.insert(key, merged_value);
    }
    Value::Object(merged)
}

fn merge_entity_maps(values: &[&Value]) -> Value {
    merge_label_maps(values, true)
}

fn merge_relation_maps(values: &[&Value]) -> Value {
    merge_label_maps(values, false)
}

fn merge_label_maps(values: &[&Value], remove_overlaps: bool) -> Value {
    let mut labels = Vec::new();
    let mut seen = HashSet::new();
    for v in values {
        if let Value::Object(m) = v {
            for k in m.keys() {
                if seen.insert(k.clone()) {
                    labels.push(k.clone());
                }
            }
        }
    }

    let mut merged = Map::new();
    for label in labels {
        let mut items = Vec::new();
        for v in values {
            if let Value::Object(m) = v {
                if let Some(val) = m.get(&label) {
                    items.extend(as_list(val));
                }
            }
        }
        merged.insert(label, Value::Array(dedupe_items(items, remove_overlaps)));
    }
    Value::Object(merged)
}

fn merge_values(values: &[&Value]) -> Value {
    let non_empty: Vec<&Value> = values
        .iter()
        .copied()
        .filter(|v| !is_empty_bucket(v))
        .collect();

    if non_empty.is_empty() {
        return values.first().map(|v| (*v).clone()).unwrap_or(Value::Null);
    }

    if non_empty.iter().all(|v| is_classification_dict(v)) {
        let mut best: Option<&Value> = None;
        let mut best_conf = f64::NEG_INFINITY;
        for v in &non_empty {
            let conf = v.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            if best.is_none() || conf > best_conf {
                best = Some(v);
                best_conf = conf;
            }
        }
        return best.unwrap().clone();
    }

    if non_empty.iter().all(|v| matches!(v, Value::String(_))) {
        let strs: Vec<&str> = non_empty.iter().map(|v| v.as_str().unwrap()).collect();
        let mut counts: std::collections::HashMap<&str, i64> = std::collections::HashMap::new();
        for s in &strs {
            *counts.entry(*s).or_insert(0) += 1;
        }
        let mut best_idx = 0usize;
        let mut best_score = (i64::MIN, i64::MIN);
        for (i, s) in strs.iter().enumerate() {
            let first_index = strs.iter().position(|x| x == s).unwrap() as i64;
            let score = (counts[s], -first_index);
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        return Value::String(strs[best_idx].to_string());
    }

    if non_empty.iter().all(|v| matches!(v, Value::Array(_))) {
        let mut items = Vec::new();
        for v in &non_empty {
            if let Value::Array(a) = v {
                items.extend(a.clone());
            }
        }
        return Value::Array(dedupe_items(items, false));
    }

    if non_empty.iter().all(|v| matches!(v, Value::Object(_))) {
        return merge_nested_dicts(&non_empty);
    }

    non_empty[0].clone()
}

fn merge_nested_dicts(values: &[&Value]) -> Value {
    let mut keys = Vec::new();
    let mut seen = HashSet::new();
    for v in values {
        if let Value::Object(m) = v {
            for k in m.keys() {
                if seen.insert(k.clone()) {
                    keys.push(k.clone());
                }
            }
        }
    }

    let mut merged = Map::new();
    for key in keys {
        let sub_values: Vec<&Value> = values
            .iter()
            .filter_map(|v| v.as_object().and_then(|m| m.get(&key)))
            .collect();
        merged.insert(key, merge_values(&sub_values));
    }
    Value::Object(merged)
}

// =============================================================================
// Dedup / canonicalization helpers
// =============================================================================

fn dedupe_items(items: Vec<Value>, remove_overlaps: bool) -> Vec<Value> {
    let (span_items, other_items): (Vec<Value>, Vec<Value>) =
        items.into_iter().partition(is_span_dict_value);

    let mut deduped = Vec::new();

    if !span_items.is_empty() {
        let mut sorted_spans = span_items;
        // Stable descending sort by confidence (ties keep original order),
        // matching Python's `sorted(key=..., reverse=True)`.
        sorted_spans.sort_by(|a, b| {
            let ca = a.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            let cb = b.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
            cb.partial_cmp(&ca).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut selected: Vec<Value> = Vec::new();
        let mut seen_spans: HashSet<(String, i64, i64)> = HashSet::new();
        for item in sorted_spans {
            let key = span_key(&item);
            if seen_spans.contains(&key) {
                continue;
            }
            if remove_overlaps
                && selected
                    .iter()
                    .any(|existing| spans_overlap(&item, existing))
            {
                continue;
            }
            seen_spans.insert(key);
            selected.push(item);
        }

        selected.sort_by(|a, b| {
            let ka = (as_i64(&a["start"]), as_i64(&a["end"]), text_of(a));
            let kb = (as_i64(&b["start"]), as_i64(&b["end"]), text_of(b));
            ka.cmp(&kb)
        });

        deduped.extend(selected);
    }

    let mut seen_other = HashSet::new();
    for item in other_items {
        let key = canonical_key(&item);
        if seen_other.insert(key) {
            deduped.push(item);
        }
    }

    deduped
}

fn canonical_key(value: &Value) -> String {
    fn canon(v: &Value) -> Value {
        match v {
            Value::Object(m) => {
                let mut sorted: Vec<(String, Value)> =
                    m.iter().map(|(k, v)| (k.clone(), canon(v))).collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                let mut out = Map::new();
                for (k, v) in sorted {
                    out.insert(k, v);
                }
                Value::Object(out)
            }
            Value::Array(a) => Value::Array(a.iter().map(canon).collect()),
            other => other.clone(),
        }
    }
    canon(value).to_string()
}

fn strip_span_metadata(value: &Value, include_confidence: bool, include_spans: bool) -> Value {
    match value {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|i| strip_span_metadata(i, include_confidence, include_spans))
                .collect(),
        ),
        Value::Object(map) => {
            if is_span_dict(map) {
                if !include_confidence && !include_spans {
                    return map
                        .get("text")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new()));
                }
                let mut stripped = Map::new();
                stripped.insert(
                    "text".into(),
                    map.get("text")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                if include_confidence {
                    if let Some(c) = map.get("confidence") {
                        stripped.insert("confidence".into(), c.clone());
                    }
                }
                if include_spans {
                    stripped.insert("start".into(), map["start"].clone());
                    stripped.insert("end".into(), map["end"].clone());
                }
                Value::Object(stripped)
            } else {
                let mut out = Map::new();
                for (k, v) in map {
                    out.insert(
                        k.clone(),
                        strip_span_metadata(v, include_confidence, include_spans),
                    );
                }
                Value::Object(out)
            }
        }
        other => other.clone(),
    }
}

// =============================================================================
// Small Value helpers
// =============================================================================

fn as_list(value: &Value) -> Vec<Value> {
    match value {
        Value::Null => vec![],
        Value::Array(a) => a.clone(),
        other => vec![other.clone()],
    }
}

fn as_i64(value: &Value) -> i64 {
    value.as_i64().unwrap_or(0)
}

fn text_of(value: &Value) -> String {
    value
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn is_empty_bucket(v: &Value) -> bool {
    matches!(v, Value::Null)
        || matches!(v, Value::Object(m) if m.is_empty())
        || matches!(v, Value::Array(a) if a.is_empty())
}

fn is_classification_dict(v: &Value) -> bool {
    matches!(v, Value::Object(m) if m.contains_key("label") && m.contains_key("confidence"))
}

fn is_span_dict(map: &Map<String, Value>) -> bool {
    map.contains_key("text")
        && matches!(map.get("start"), Some(Value::Number(n)) if n.is_i64() || n.is_u64())
        && matches!(map.get("end"), Some(Value::Number(n)) if n.is_i64() || n.is_u64())
}

fn is_span_dict_value(v: &Value) -> bool {
    matches!(v, Value::Object(m) if is_span_dict(m))
}

fn spans_overlap(left: &Value, right: &Value) -> bool {
    let (ls, le) = (as_i64(&left["start"]), as_i64(&left["end"]));
    let (rs, re) = (as_i64(&right["start"]), as_i64(&right["end"]));
    !(le <= rs || ls >= re)
}

fn span_key(item: &Value) -> (String, i64, i64) {
    (
        text_of(item).to_lowercase(),
        as_i64(&item["start"]),
        as_i64(&item["end"]),
    )
}
