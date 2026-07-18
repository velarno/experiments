use thiserror::Error;

/// Errors produced by this crate.
#[derive(Debug, Error)]
pub enum GlinerError {
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),

    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] tokenizers::Error),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("hub error: {0}")]
    Hub(#[from] hf_hub::api::sync::ApiError),

    #[error("invalid schema: {0}")]
    InvalidSchema(String),

    #[error("unsupported model: {0}")]
    UnsupportedModel(String),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, GlinerError>;
