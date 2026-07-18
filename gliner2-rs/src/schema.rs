//! Port of `gliner2.inference.schema` (`Schema`, `StructureBuilder`,
//! `RegexValidator`) and `gliner2.inference.schema_model` (`SchemaInput`
//! validation, reimplemented by hand instead of pulling in a pydantic
//! equivalent).
//!
//! # Deviation from the Python fluent API
//!
//! Python's `Schema.structure("x").field("a").field("b")` works because
//! `StructureBuilder.__getattr__` auto-finishes the pending structure the
//! moment a `Schema`-only method/attribute is accessed on it. Rust's borrow
//! checker doesn't support that kind of dynamic redirection cleanly, so
//! [`StructureBuilder`] here is an owned, consuming builder that you finish
//! explicitly with [`Schema::add_structure`]:
//!
//! ```
//! use gliner2::schema::{Schema, StructureBuilder, FieldOptions};
//!
//! let mut schema = Schema::new();
//! schema.add_structure(
//!     StructureBuilder::new("restaurant")
//!         .field("name", FieldOptions::default())
//!         .field("cuisine", FieldOptions::default().with_description("type of food")),
//! );
//! schema.entities(["person", "company"].into());
//! ```
//!
//! Every schema shape the Python library can build is still reachable —
//! only the chaining syntax changes.

use std::collections::HashMap;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{GlinerError, Result};

// =============================================================================
// RegexValidator
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValidatorMode {
    Full,
    Partial,
}

/// Port of `gliner2.inference.schema.RegexValidator`.
#[derive(Debug, Clone)]
pub struct RegexValidator {
    re: Regex,
    exclude: bool,
}

impl RegexValidator {
    /// `mode = Full` (Python default), case-insensitive (Python default
    /// `flags=re.IGNORECASE`), `exclude = false`.
    pub fn new(pattern: &str) -> Result<Self> {
        Self::with_options(pattern, ValidatorMode::Full, false, true)
    }

    pub fn with_options(
        pattern: &str,
        mode: ValidatorMode,
        exclude: bool,
        case_insensitive: bool,
    ) -> Result<Self> {
        let flags = if case_insensitive { "(?i)" } else { "" };
        let anchored = match mode {
            ValidatorMode::Full => format!("{flags}\\A(?:{pattern})\\z"),
            ValidatorMode::Partial => format!("{flags}{pattern}"),
        };
        let re = Regex::new(&anchored)
            .map_err(|e| GlinerError::InvalidSchema(format!("invalid regex {pattern:?}: {e}")))?;
        Ok(Self { re, exclude })
    }

    pub fn validate(&self, text: &str) -> bool {
        let matched = self.re.is_match(text);
        if self.exclude {
            !matched
        } else {
            matched
        }
    }
}

// =============================================================================
// Shared small types
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Dtype {
    Str,
    #[default]
    List,
}

#[derive(Debug, Clone)]
pub struct StructureField {
    pub name: String,
    pub choices: Option<Vec<String>>,
    pub description: Option<String>,
    pub dtype: Dtype,
    pub threshold: Option<f32>,
    pub validators: Vec<RegexValidator>,
}

#[derive(Debug, Clone, Default)]
pub struct FieldOptions {
    pub dtype: Dtype,
    pub choices: Option<Vec<String>>,
    pub description: Option<String>,
    pub threshold: Option<f32>,
    pub validators: Vec<RegexValidator>,
}

impl FieldOptions {
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
    pub fn with_choices(mut self, choices: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.choices = Some(choices.into_iter().map(Into::into).collect());
        self
    }
    pub fn with_dtype(mut self, dtype: Dtype) -> Self {
        self.dtype = dtype;
        self
    }
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = Some(threshold);
        self
    }
    pub fn with_validators(mut self, validators: Vec<RegexValidator>) -> Self {
        self.validators = validators;
        self
    }
}

#[derive(Debug, Clone, Default)]
pub struct ClassificationConfig {
    pub task: String,
    pub labels: Vec<String>,
    pub multi_label: bool,
    pub cls_threshold: f32,
    pub true_label: Vec<String>,
    pub label_descriptions: Option<Vec<(String, String)>>,
    pub prompt: Option<String>,
    pub examples: Vec<(String, String)>,
    /// "auto" (default), "sigmoid", or "softmax" — see `_extract_classification_result`.
    pub class_act: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct EntityMeta {
    pub dtype: Dtype,
    pub threshold: Option<f32>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct RelationMeta {
    pub threshold: Option<f32>,
}

/// The plain-data schema document — analogous to `Schema.schema` (the raw
/// dict) in Python. This is what a bare `{"entities": [...], ...}` schema
/// (no builder metadata) deserializes into, and what `Schema::build()`
/// returns.
#[derive(Debug, Clone, Default)]
pub struct SchemaDoc {
    pub json_structures: Vec<(String, Vec<StructureField>)>,
    pub classifications: Vec<ClassificationConfig>,
    pub entities: Vec<String>,
    pub entity_descriptions: Vec<(String, String)>,
    pub relations: Vec<String>,
}

// =============================================================================
// StructureBuilder
// =============================================================================

/// Owned, consuming builder for one `json_structures` occurrence. Finish it
/// with [`Schema::add_structure`].
#[derive(Debug, Clone)]
pub struct StructureBuilder {
    parent: String,
    fields: Vec<StructureField>,
}

impl StructureBuilder {
    pub fn new(parent: impl Into<String>) -> Self {
        Self {
            parent: parent.into(),
            fields: Vec::new(),
        }
    }

    pub fn field(mut self, name: impl Into<String>, opts: FieldOptions) -> Self {
        self.fields.push(StructureField {
            name: name.into(),
            choices: opts.choices,
            description: opts.description,
            dtype: opts.dtype,
            threshold: opts.threshold,
            validators: opts.validators,
        });
        self
    }
}

// =============================================================================
// Schema
// =============================================================================

/// Port of `gliner2.inference.schema.Schema`.
#[derive(Debug, Clone, Default)]
pub struct Schema {
    doc: SchemaDoc,
    pub(crate) entity_metadata: HashMap<String, EntityMeta>,
    pub(crate) field_metadata: HashMap<String, (Dtype, Option<f32>, Vec<RegexValidator>)>,
    pub(crate) field_orders: HashMap<String, Vec<String>>,
    pub(crate) relation_metadata: HashMap<String, RelationMeta>,
}

impl Schema {
    pub fn new() -> Self {
        Self::default()
    }

    /// Finish a [`StructureBuilder`], appending it to `json_structures` and
    /// recording per-field metadata (mirrors `StructureBuilder._auto_finish`).
    pub fn add_structure(&mut self, builder: StructureBuilder) -> &mut Self {
        let field_order: Vec<String> = builder.fields.iter().map(|f| f.name.clone()).collect();
        for f in &builder.fields {
            self.field_metadata.insert(
                format!("{}.{}", builder.parent, f.name),
                (f.dtype, f.threshold, f.validators.clone()),
            );
        }
        self.field_orders
            .insert(builder.parent.clone(), field_order);
        self.doc
            .json_structures
            .push((builder.parent, builder.fields));
        self
    }

    pub fn classification(
        &mut self,
        task: impl Into<String>,
        labels: LabelsArg,
        multi_label: bool,
        cls_threshold: f32,
    ) -> &mut Self {
        let (label_names, label_descs) = labels.into_parts();
        self.doc.classifications.push(ClassificationConfig {
            task: task.into(),
            labels: label_names,
            multi_label,
            cls_threshold,
            true_label: vec!["N/A".to_string()],
            label_descriptions: label_descs,
            prompt: None,
            examples: Vec::new(),
            class_act: None,
        });
        self
    }

    /// Like [`Schema::classification`] but allows setting `prompt`,
    /// `examples`, and `class_act` (Python's `**kwargs` passthrough).
    pub fn classification_with(&mut self, mut cfg: ClassificationConfig) -> &mut Self {
        if cfg.true_label.is_empty() {
            cfg.true_label = vec!["N/A".to_string()];
        }
        self.doc.classifications.push(cfg);
        self
    }

    pub fn entities(&mut self, entity_types: EntityTypesArg) -> &mut Self {
        for (name, meta) in entity_types.into_entries() {
            if !self.doc.entities.contains(&name) {
                self.doc.entities.push(name.clone());
            }
            if let Some(desc) = &meta.description {
                if let Some(existing) = self
                    .doc
                    .entity_descriptions
                    .iter_mut()
                    .find(|(n, _)| n == &name)
                {
                    existing.1 = desc.clone();
                } else {
                    self.doc
                        .entity_descriptions
                        .push((name.clone(), desc.clone()));
                }
            }
            self.entity_metadata.insert(name, meta);
        }
        self
    }

    pub fn relations(
        &mut self,
        relation_types: RelationTypesArg,
        threshold: Option<f32>,
    ) -> &mut Self {
        for (name, rel_threshold) in relation_types.into_entries() {
            if !self.doc.relations.contains(&name) {
                self.doc.relations.push(name.clone());
            }
            self.relation_metadata.insert(
                name,
                RelationMeta {
                    threshold: rel_threshold.or(threshold),
                },
            );
        }
        self
    }

    pub fn build(&mut self) -> SchemaDoc {
        self.doc.clone()
    }

    pub fn doc(&self) -> &SchemaDoc {
        &self.doc
    }

    // =========================================================================
    // from_dict / from_json / to_dict — port of the JSON convenience API.
    // =========================================================================

    pub fn from_dict(value: Value) -> Result<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| GlinerError::InvalidSchema("schema must be a JSON object".into()))?;

        let has_entities = obj.contains_key("entities");
        let has_structures = obj.contains_key("structures");
        let has_classifications = obj.contains_key("classifications");
        let has_relations = obj.contains_key("relations");
        if !(has_entities || has_structures || has_classifications || has_relations) {
            return Err(GlinerError::InvalidSchema(
                "At least one of entities, structures, classifications, or relations must be provided"
                    .into(),
            ));
        }

        let mut schema = Schema::new();

        if let Some(entities) = obj.get("entities") {
            schema.entities(EntityTypesArg::from_json(entities)?);
        }

        if let Some(structures) = obj.get("structures") {
            let structures = structures
                .as_object()
                .ok_or_else(|| GlinerError::InvalidSchema("structures must be an object".into()))?;
            if structures.is_empty() {
                return Err(GlinerError::InvalidSchema(
                    "structures dict cannot be empty".into(),
                ));
            }
            for (name, def) in structures {
                if name.trim().is_empty() {
                    return Err(GlinerError::InvalidSchema(
                        "structure names cannot be empty strings".into(),
                    ));
                }
                let fields = def.get("fields").and_then(Value::as_array).ok_or_else(|| {
                    GlinerError::InvalidSchema(format!("structure {name:?} missing fields"))
                })?;
                if fields.is_empty() {
                    return Err(GlinerError::InvalidSchema(format!(
                        "structure {name:?} fields cannot be empty"
                    )));
                }
                let mut builder = StructureBuilder::new(name.clone());
                for f in fields {
                    let fname = f
                        .get("name")
                        .and_then(Value::as_str)
                        .ok_or_else(|| GlinerError::InvalidSchema("field missing name".into()))?;
                    let dtype = match f.get("dtype").and_then(Value::as_str) {
                        Some("str") => Dtype::Str,
                        _ => Dtype::List,
                    };
                    let choices: Option<Vec<String>> =
                        f.get("choices").and_then(Value::as_array).map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        });
                    let description = f
                        .get("description")
                        .and_then(Value::as_str)
                        .map(String::from);
                    let mut opts = FieldOptions::default().with_dtype(dtype);
                    if let Some(c) = choices {
                        opts = opts.with_choices(c);
                    }
                    if let Some(d) = description {
                        opts = opts.with_description(d);
                    }
                    builder = builder.field(fname, opts);
                }
                schema.add_structure(builder);
            }
        }

        if let Some(classifications) = obj.get("classifications") {
            let classifications = classifications.as_array().ok_or_else(|| {
                GlinerError::InvalidSchema("classifications must be an array".into())
            })?;
            if classifications.is_empty() {
                return Err(GlinerError::InvalidSchema(
                    "classifications list cannot be empty".into(),
                ));
            }
            let mut seen_tasks = std::collections::HashSet::new();
            for c in classifications {
                let task = c.get("task").and_then(Value::as_str).ok_or_else(|| {
                    GlinerError::InvalidSchema("classification missing task".into())
                })?;
                if !seen_tasks.insert(task.to_string()) {
                    return Err(GlinerError::InvalidSchema(
                        "classification task names must be unique".into(),
                    ));
                }
                let labels: Vec<String> = c
                    .get("labels")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        GlinerError::InvalidSchema("classification missing labels".into())
                    })?
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect();
                if labels.len() < 2 {
                    return Err(GlinerError::InvalidSchema(
                        "classification labels must contain at least 2 entries".into(),
                    ));
                }
                let unique: std::collections::HashSet<&String> = labels.iter().collect();
                if unique.len() != labels.len() {
                    return Err(GlinerError::InvalidSchema("labels must be unique".into()));
                }
                let multi_label = c
                    .get("multi_label")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                schema.classification(task, LabelsArg::Names(labels), multi_label, 0.5);
            }
        }

        if let Some(relations) = obj.get("relations") {
            schema.relations(RelationTypesArg::from_json(relations)?, None);
        }

        Ok(schema)
    }

    pub fn from_json(json_str: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(json_str)?;
        Self::from_dict(value)
    }

    pub fn to_dict(&self) -> Value {
        let mut root = Map::new();

        if !self.doc.entities.is_empty() {
            if !self.doc.entity_descriptions.is_empty() {
                let mut m = Map::new();
                for (k, v) in &self.doc.entity_descriptions {
                    m.insert(k.clone(), Value::String(v.clone()));
                }
                root.insert("entities".into(), Value::Object(m));
            } else {
                root.insert(
                    "entities".into(),
                    Value::Array(
                        self.doc
                            .entities
                            .iter()
                            .cloned()
                            .map(Value::String)
                            .collect(),
                    ),
                );
            }
        }

        if !self.doc.json_structures.is_empty() {
            let mut structures = Map::new();
            for (parent, fields) in &self.doc.json_structures {
                let order = self
                    .field_orders
                    .get(parent)
                    .cloned()
                    .unwrap_or_else(|| fields.iter().map(|f| f.name.clone()).collect());
                let mut field_list = Vec::new();
                for name in &order {
                    let Some(field) = fields.iter().find(|f| &f.name == name) else {
                        continue;
                    };
                    let mut f = Map::new();
                    f.insert("name".into(), Value::String(field.name.clone()));
                    if field.dtype != Dtype::List {
                        f.insert("dtype".into(), Value::String("str".into()));
                    }
                    if let Some(choices) = &field.choices {
                        f.insert(
                            "choices".into(),
                            Value::Array(choices.iter().cloned().map(Value::String).collect()),
                        );
                    }
                    if let Some(desc) = &field.description {
                        f.insert("description".into(), Value::String(desc.clone()));
                    }
                    field_list.push(Value::Object(f));
                }
                let mut s = Map::new();
                s.insert("fields".into(), Value::Array(field_list));
                structures.insert(parent.clone(), Value::Object(s));
            }
            root.insert("structures".into(), Value::Object(structures));
        }

        if !self.doc.classifications.is_empty() {
            let mut list = Vec::new();
            for c in &self.doc.classifications {
                let mut m = Map::new();
                m.insert("task".into(), Value::String(c.task.clone()));
                m.insert(
                    "labels".into(),
                    Value::Array(c.labels.iter().cloned().map(Value::String).collect()),
                );
                if c.multi_label {
                    m.insert("multi_label".into(), Value::Bool(true));
                }
                list.push(Value::Object(m));
            }
            root.insert("classifications".into(), Value::Array(list));
        }

        if !self.doc.relations.is_empty() {
            root.insert(
                "relations".into(),
                Value::Array(
                    self.doc
                        .relations
                        .iter()
                        .cloned()
                        .map(Value::String)
                        .collect(),
                ),
            );
        }

        Value::Object(root)
    }
}

// =============================================================================
// Ergonomic argument enums (mirror Python's Union[str, List[str], Dict[...]])
// =============================================================================

/// `entity_types: Union[str, List[str], Dict[str, Union[str, EntityMeta]]]`
pub enum EntityTypesArg {
    One(String),
    Many(Vec<String>),
    WithMeta(Vec<(String, EntityMeta)>),
}

impl EntityTypesArg {
    fn into_entries(self) -> Vec<(String, EntityMeta)> {
        match self {
            EntityTypesArg::One(s) => vec![(s, EntityMeta::default())],
            EntityTypesArg::Many(v) => v.into_iter().map(|s| (s, EntityMeta::default())).collect(),
            EntityTypesArg::WithMeta(v) => v,
        }
    }

    fn from_json(value: &Value) -> Result<Self> {
        match value {
            Value::Array(a) => {
                if a.is_empty() {
                    return Err(GlinerError::InvalidSchema(
                        "entities list cannot be empty".into(),
                    ));
                }
                let names: Vec<String> = a
                    .iter()
                    .map(|v| {
                        v.as_str().map(String::from).ok_or_else(|| {
                            GlinerError::InvalidSchema("entity name must be a string".into())
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(EntityTypesArg::Many(names))
            }
            Value::Object(o) => {
                if o.is_empty() {
                    return Err(GlinerError::InvalidSchema(
                        "entities dict cannot be empty".into(),
                    ));
                }
                let entries = o
                    .iter()
                    .map(|(k, v)| {
                        let desc = v.as_str().map(String::from);
                        (
                            k.clone(),
                            EntityMeta {
                                dtype: Dtype::List,
                                threshold: None,
                                description: desc,
                            },
                        )
                    })
                    .collect();
                Ok(EntityTypesArg::WithMeta(entries))
            }
            Value::String(s) => Ok(EntityTypesArg::One(s.clone())),
            _ => Err(GlinerError::InvalidSchema("invalid entities format".into())),
        }
    }
}

impl From<&str> for EntityTypesArg {
    fn from(s: &str) -> Self {
        EntityTypesArg::One(s.to_string())
    }
}
impl From<Vec<&str>> for EntityTypesArg {
    fn from(v: Vec<&str>) -> Self {
        EntityTypesArg::Many(v.into_iter().map(String::from).collect())
    }
}
impl<const N: usize> From<[&str; N]> for EntityTypesArg {
    fn from(v: [&str; N]) -> Self {
        EntityTypesArg::Many(v.into_iter().map(String::from).collect())
    }
}

impl EntityTypesArg {
    /// `entities({name: description, ...})` — order of `pairs` is preserved.
    pub fn with_descriptions(
        pairs: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
    ) -> Self {
        EntityTypesArg::WithMeta(
            pairs
                .into_iter()
                .map(|(name, desc)| {
                    (
                        name.into(),
                        EntityMeta {
                            dtype: Dtype::List,
                            threshold: None,
                            description: Some(desc.into()),
                        },
                    )
                })
                .collect(),
        )
    }
}

/// `relation_types: Union[str, List[str], Dict[str, ...]]`
pub enum RelationTypesArg {
    One(String),
    Many(Vec<String>),
}

impl RelationTypesArg {
    fn into_entries(self) -> Vec<(String, Option<f32>)> {
        match self {
            RelationTypesArg::One(s) => vec![(s, None)],
            RelationTypesArg::Many(v) => v.into_iter().map(|s| (s, None)).collect(),
        }
    }

    fn from_json(value: &Value) -> Result<Self> {
        match value {
            Value::Array(a) => {
                if a.is_empty() {
                    return Err(GlinerError::InvalidSchema(
                        "relations list cannot be empty".into(),
                    ));
                }
                let names: Vec<String> = a
                    .iter()
                    .map(|v| {
                        v.as_str().map(String::from).ok_or_else(|| {
                            GlinerError::InvalidSchema("relation name must be a string".into())
                        })
                    })
                    .collect::<Result<_>>()?;
                Ok(RelationTypesArg::Many(names))
            }
            Value::Object(o) => {
                if o.is_empty() {
                    return Err(GlinerError::InvalidSchema(
                        "relations dict cannot be empty".into(),
                    ));
                }
                Ok(RelationTypesArg::Many(o.keys().cloned().collect()))
            }
            Value::String(s) => Ok(RelationTypesArg::One(s.clone())),
            _ => Err(GlinerError::InvalidSchema(
                "invalid relations format".into(),
            )),
        }
    }
}

impl From<&str> for RelationTypesArg {
    fn from(s: &str) -> Self {
        RelationTypesArg::One(s.to_string())
    }
}
impl From<Vec<&str>> for RelationTypesArg {
    fn from(v: Vec<&str>) -> Self {
        RelationTypesArg::Many(v.into_iter().map(String::from).collect())
    }
}

/// `labels: Union[List[str], Dict[str, str]]`
pub enum LabelsArg {
    Names(Vec<String>),
    WithDescriptions(Vec<(String, String)>),
}

impl LabelsArg {
    fn into_parts(self) -> (Vec<String>, Option<Vec<(String, String)>>) {
        match self {
            LabelsArg::Names(n) => (n, None),
            LabelsArg::WithDescriptions(d) => {
                let names = d.iter().map(|(k, _)| k.clone()).collect();
                (names, Some(d))
            }
        }
    }
}

impl From<Vec<&str>> for LabelsArg {
    fn from(v: Vec<&str>) -> Self {
        LabelsArg::Names(v.into_iter().map(String::from).collect())
    }
}
