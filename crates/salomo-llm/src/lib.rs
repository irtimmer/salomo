//! LLM messages and providers for salomo.

pub mod decision;
mod delta;
pub mod messages;
pub mod mixture;
pub mod model;
pub mod provider;
pub mod settings;
mod sse;

use std::time::Duration;

pub use decision::*;
pub use messages::*;
pub use mixture::MixtureModel;
pub use model::{ChatModel, CompletionOptions, DecisionModel};
pub use provider::{
    BoxProvider, ChunkStream, DecisionProvider, DynProvider, GeminiProvider, LlamaCppProvider,
    LlmProvider, OpenAIProvider, ProviderBuilder, ProviderKind, UnknownProvider,
};
pub use settings::{ModelSettings, ModelSettingsBuilder, ReasoningEffort};

/// Default request timeout of the providers.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("request has `stream` set: use stream() instead")]
    UnexpectedStream,
    #[error("request does not have `stream` set: use completion() instead")]
    StreamNotSet,
    #[error("API key is not a valid header value")]
    InvalidApiKey,
    #[error(transparent)]
    Http(#[from] reqwest::Error),
    /// The connection failed during a stream.
    #[error(transparent)]
    Stream(#[from] std::io::Error),
    #[error("invalid response: {0}")]
    Json(#[from] serde_json::Error),
    #[error("none of the proposers returned an answer")]
    NoProposals,
    /// An error reported by the server, as the status of the response or later
    /// in a stream, with its explanation.
    #[error("{0}")]
    Api(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
