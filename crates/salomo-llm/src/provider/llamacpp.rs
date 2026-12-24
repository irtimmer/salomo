use std::env;
use std::time::Duration;

use futures::{StreamExt, stream};
use serde_json::{Value, json};

use super::openai::non_empty;
use super::{ChunkStream, DecisionProvider, LlmProvider, OpenAIProvider, response};
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionRequest, CompletionTokensDetails, Usage};
use crate::{DEFAULT_TIMEOUT, Result};

const DEFAULT_BASE_URL: &str = "http://127.0.0.1:9931/v1";

/// Provider for a llama.cpp server through its OpenAI-compatible API.
///
/// The server does not report how many of the tokens are reasoning, so they
/// are counted with an extra request to its `/tokenize` endpoint. If that
/// fails the usage is left without these details.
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

    /// Adds the number of reasoning tokens to `usage`, if the server did not.
    async fn count_reasoning(&self, usage: &mut Usage, model: &str, reasoning: &str) {
        if usage.completion_tokens_details.is_some() {
            return;
        }
        let body = json!({ "model": model, "content": reasoning });
        // On failure the usage stays as it is: the completion itself is fine
        if let Ok(response) = self.inner.post("../tokenize", &body).await
            && let Ok(response) = response.json::<Value>().await
            && let Some(tokens) = response["tokens"].as_array()
        {
            usage.completion_tokens_details = Some(CompletionTokensDetails {
                reasoning_tokens: tokens.len() as u64,
            });
        }
    }
}

impl LlmProvider for LlamaCppProvider {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion> {
        let mut completion = self.inner.completion(request).await?;
        if let Some(usage) = &mut completion.usage {
            let messages = completion.choices.iter().map(|c| &c.message);
            let reasoning: String = messages
                .filter_map(|m| m.reasoning_content.as_deref())
                .collect();
            self.count_reasoning(usage, &request.model, &reasoning)
                .await;
        }
        Ok(completion)
    }

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream> {
        let chunks = self.inner.stream(request).await?;
        let state = (chunks, self.clone(), request.model.clone(), String::new());
        let chunks = stream::unfold(state, |mut state| async move {
            let (chunks, provider, model, reasoning) = &mut state;
            let mut chunk = chunks.next().await?;
            if let Ok(chunk) = &mut chunk {
                let deltas = chunk.choices.iter().map(|c| &c.delta);
                reasoning.extend(deltas.filter_map(|d| d.reasoning_content.as_deref()));
                // Only on the last chunk
                if let Some(usage) = &mut chunk.usage {
                    provider.count_reasoning(usage, model, reasoning).await;
                }
            }
            Some((chunk, state))
        });
        Ok(chunks.boxed())
    }
}

impl DecisionProvider for LlamaCppProvider {
    async fn decide(&self, request: &DecisionRequest) -> Result<DecisionResponse> {
        let response = self.inner.post("systemone", request).await?;
        response::parse(&response.bytes().await?)
    }
}
