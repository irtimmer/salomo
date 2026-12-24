use std::future::ready;

use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderName};

use super::http::{Api, HttpClient, ProviderBuilder};
use super::{ChunkStream, LlmProvider, response};
use crate::messages::{ChatCompletion, ChatCompletionRequest};
use crate::{Error, Result, sse};

/// The API key header of OpenAI and compatible servers.
pub(super) const BEARER: (HeaderName, &str) = (AUTHORIZATION, "Bearer ");

/// Provider for the OpenAI chat completions API, or any compatible server.
#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    http: HttpClient,
}

impl OpenAIProvider {
    /// Builds a provider. The environment variables are `OPENAI_BASE_URL` and
    /// `OPENAI_API_KEY`.
    pub fn builder() -> ProviderBuilder<Self> {
        let api = Api {
            base_url: "https://api.openai.com/v1",
            base_url_env: "OPENAI_BASE_URL",
            api_key_env: &["OPENAI_API_KEY"],
            api_key_header: BEARER,
        };
        ProviderBuilder::new(api, Self::new)
    }

    pub(super) fn new(http: HttpClient) -> Self {
        Self { http }
    }

    /// Creates a provider configured from the environment.
    pub fn from_env() -> Result<Self> {
        Self::builder().build()
    }
}

impl LlmProvider for OpenAIProvider {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion> {
        if request.stream {
            return Err(Error::UnexpectedStream);
        }

        let response = self.http.post("chat/completions", request).await?;
        response::parse(&response.bytes().await?)
    }

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream> {
        if !request.stream {
            return Err(Error::StreamNotSet);
        }

        let response = self.http.post("chat/completions", request).await?;

        // Server-sent events: only "data:" lines carry chunks, ended by "data: [DONE]"
        let chunks = sse::data(response.bytes_stream())
            .take_while(|data| ready(!matches!(data, Ok(data) if data == "[DONE]")))
            .map(|data| response::parse(data?.as_bytes()));
        Ok(chunks.boxed())
    }
}
