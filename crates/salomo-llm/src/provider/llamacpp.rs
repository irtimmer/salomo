use std::env;
use std::time::Duration;

use super::openai::non_empty;
use super::{ChunkStream, DecisionProvider, LlmProvider, OpenAIProvider};
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionRequest};
use crate::{DEFAULT_TIMEOUT, Result};

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:9931/v1";

/// Provider for a llama.cpp server through its OpenAI-compatible API.
#[derive(Debug, Clone)]
pub struct LlamaCppProvider {
    inner: OpenAIProvider,
}

impl LlamaCppProvider {
    /// Creates a provider.
    ///
    /// `base_url` falls back to `LLAMA_BASE_URL`, then to a local server on
    /// port 9931. `api_key` falls back to `LLAMA_API_KEY`, never to
    /// `OPENAI_API_KEY`. A `timeout` of `None` disables the request timeout.
    pub fn new(
        base_url: Option<&str>,
        api_key: Option<&str>,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let base_url = non_empty(base_url.map(str::to_owned))
            .or_else(|| non_empty(env::var("LLAMA_BASE_URL").ok()))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        let api_key = non_empty(api_key.map(str::to_owned))
            .or_else(|| env::var("LLAMA_API_KEY").ok())
            // "" (not None) so OpenAIProvider does not fall back to OPENAI_API_KEY
            .unwrap_or_default();

        Ok(Self {
            inner: OpenAIProvider::new(Some(&base_url), Some(&api_key), timeout)?,
        })
    }

    /// Creates a provider configured from the environment with the default timeout.
    pub fn from_env() -> Result<Self> {
        Self::new(None, None, Some(DEFAULT_TIMEOUT))
    }
}

impl LlmProvider for LlamaCppProvider {
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        self.inner.completion(request).await
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        self.inner.stream(request).await
    }
}

impl DecisionProvider for LlamaCppProvider {
    async fn decide(&self, request: &DecisionRequest) -> Result<DecisionResponse> {
        let response = self.inner.post("systemone", request).await?;
        Ok(serde_json::from_slice(&response.bytes().await?)?)
    }
}
