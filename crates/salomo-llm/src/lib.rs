//! LLM messages and providers for salomo.

pub mod messages;
pub mod model;
pub mod provider;

use std::time::Duration;

pub use messages::*;
pub use model::ChatModel;
pub use provider::{LlamaCppProvider, LlmProvider, OpenAIProvider};

/// Default request timeout of the providers.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("streaming is not supported")]
    StreamingNotSupported,
    #[error("API key is not a valid header value")]
    InvalidApiKey,
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    #[error("invalid response: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
