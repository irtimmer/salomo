mod builder;
mod gemini;
mod kind;
mod llamacpp;
mod openai;
mod response;

use async_trait::async_trait;
pub use builder::ProviderBuilder;
use futures::stream::BoxStream;
pub use gemini::GeminiProvider;
pub use kind::ProviderKind;
pub use llamacpp::LlamaCppProvider;
pub use openai::OpenAIProvider;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionChunk, ChatCompletionRequest};

pub type ChunkStream = BoxStream<'static, Result<ChatCompletionChunk>>;

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion>;

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream>;
}

#[async_trait]
pub trait DecisionProvider: Send + Sync {
    async fn decide(&self, request: &DecisionRequest) -> Result<DecisionResponse>;
}
