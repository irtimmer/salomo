//! LLM providers.

mod llamacpp;
mod openai;

use std::future::Future;

pub use llamacpp::LlamaCppProvider;
pub use openai::OpenAIProvider;

use crate::Result;
use crate::messages::{ChatCompletion, ChatCompletionRequest};

pub trait LlmProvider {
    fn completion(
        &self,
        request: &ChatCompletionRequest,
    ) -> impl Future<Output = Result<ChatCompletion>> + Send;
}
