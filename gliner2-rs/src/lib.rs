//! Rust port of [GLiNER2](https://github.com/fastino-ai/GLiNER2) — a schema-driven
//! entity / classification / relation / structured-JSON extraction model.
//!
//! This is an **inference-only** port: training, LoRA fine-tuning, and the
//! hosted/cloud API client (`gliner2.api_client`) are intentionally not
//! ported. See the crate README for details and limitations.

pub mod chunking;
pub mod engine;
pub mod error;
pub mod model;
pub mod processor;
pub mod schema;
pub mod word_splitter;

pub use engine::{ChunkOptions, ExtractOptions, ExtractResult, GLiNER2, SchemaArg, SchemasArg};
pub use error::{GlinerError, Result};
pub use schema::{
    EntityTypesArg, LabelsArg, RegexValidator, RelationTypesArg, Schema, SchemaDoc,
    StructureBuilder,
};
