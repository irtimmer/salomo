use futures::{StreamExt, stream};
use serde_json::{Value, json};

use super::http::{Api, HttpClient, ProviderBuilder};
use super::openai::BEARER;
use super::{ChunkStream, DecisionProvider, LlmProvider, OpenAIProvider, response};
use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse};
use crate::messages::{ChatCompletion, ChatCompletionRequest, CompletionTokensDetails, Usage};

/// Provider for a llama.cpp server through its OpenAI-compatible API.
///
/// The server does not report how many of the tokens are reasoning, so they
/// are counted with an extra request to its `/tokenize` endpoint. If that
/// fails the usage is left without these details.
#[derive(Debug, Clone)]
pub struct LlamaCppProvider {
    inner: OpenAIProvider,
    /// For what is not part of the OpenAI API.
    http: HttpClient,
}

impl LlamaCppProvider {
    /// Builds a provider, by default for a local server on port 9931. The
    /// environment variables are `LLAMA_BASE_URL` and `LLAMA_API_KEY`.
    pub fn builder() -> ProviderBuilder<Self> {
        let api = Api {
            base_url: "http://127.0.0.1:9931/v1",
            base_url_env: "LLAMA_BASE_URL",
            api_key_env: &["LLAMA_API_KEY"],
            api_key_header: BEARER,
        };
        ProviderBuilder::new(api, |http| Self {
            inner: OpenAIProvider::new(http.clone()),
            http,
        })
    }

    /// Creates a provider configured from the environment.
    pub fn from_env() -> Result<Self> {
        Self::builder().build()
    }

    /// Adds the number of reasoning tokens to `usage`, if the server did not.
    async fn count_reasoning(&self, usage: &mut Usage, model: &str, reasoning: &str) {
        if usage.completion_tokens_details.is_some() {
            return;
        }
        let body = json!({ "model": model, "content": reasoning });
        // On failure the usage stays as it is: the completion itself is fine
        if let Ok(response) = self.http.post("../tokenize", &body).await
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
        let response = self.http.post("systemone", request).await?;
        response::parse(&response.bytes().await?)
    }
}
