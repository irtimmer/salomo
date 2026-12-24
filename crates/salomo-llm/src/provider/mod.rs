//! LLM providers.

mod dyn_provider;
mod gemini;
mod http;
mod llamacpp;
mod openai;
mod response;

use std::future::Future;

pub use dyn_provider::{BoxProvider, DynProvider, ProviderKind, UnknownProvider};
use futures::stream::BoxStream;
pub use gemini::GeminiProvider;
pub use http::ProviderBuilder;
pub use llamacpp::LlamaCppProvider;
pub use openai::OpenAIProvider;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionChunk, ChatCompletionRequest};

/// The chunks of a streamed completion.
pub type ChunkStream = BoxStream<'static, Result<ChatCompletionChunk>>;

pub trait LlmProvider: Send + Sync {
    /// Requests a completion; `request.stream` must not be set.
    fn completion(
        &self,
        request: &ChatCompletionRequest<'_>,
    ) -> impl Future<Output = Result<ChatCompletion>> + Send;

    /// Requests a streamed completion; `request.stream` must be set.
    fn stream(
        &self,
        request: &ChatCompletionRequest<'_>,
    ) -> impl Future<Output = Result<ChunkStream>> + Send;
}

/// A provider of decision models.
pub trait DecisionProvider: Send + Sync {
    fn decide(
        &self,
        request: &DecisionRequest,
    ) -> impl Future<Output = Result<DecisionResponse>> + Send;
}
