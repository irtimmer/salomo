//! LLM providers.

mod gemini;
mod http;
mod kind;
mod llamacpp;
mod openai;
mod response;

use async_trait::async_trait;
use futures::stream::BoxStream;
pub use gemini::GeminiProvider;
pub use http::ProviderBuilder;
pub use kind::{ProviderKind, UnknownProvider};
pub use llamacpp::LlamaCppProvider;
pub use openai::OpenAIProvider;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionChunk, ChatCompletionRequest};

/// The chunks of a streamed completion.
pub type ChunkStream = BoxStream<'static, Result<ChatCompletionChunk>>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion>;

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream>;
}

/// A provider of decision models.
#[async_trait]
pub trait DecisionProvider: Send + Sync {
    async fn decide(&self, request: &DecisionRequest) -> Result<DecisionResponse>;
}
