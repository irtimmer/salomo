use std::future::ready;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderName};
use serde::Serialize;

use super::http::{Api, HttpClient, ProviderBuilder};
use super::{ChunkStream, LlmProvider, response};
use crate::messages::{ChatCompletion, ChatCompletionRequest};
use crate::{Result, sse};

/// The API key header of OpenAI and compatible servers.
pub(super) const BEARER: (HeaderName, &str) = (AUTHORIZATION, "Bearer ");

/// Provider for the OpenAI chat completions API, or any compatible server.
#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    pub(super) http: HttpClient,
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
        ProviderBuilder::new(api, |http| Self { http })
    }

    /// Creates a provider configured from the environment.
    pub fn from_env() -> Result<Self> {
        Self::builder().build()
    }
}

/// A request for a streamed completion.
#[derive(Serialize)]
struct StreamRequest<'a> {
    #[serde(flatten)]
    request: &'a ChatCompletionRequest<'a>,
    stream: bool,
    stream_options: StreamOptions,
}

#[derive(Serialize)]
struct StreamOptions {
    /// Servers leave the usage out of the stream by default.
    include_usage: bool,
}

#[async_trait]
impl LlmProvider for OpenAIProvider {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion> {
        let response = self.http.post("chat/completions", request).await?;
        response::parse(&response.bytes().await?)
    }

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream> {
        let request = StreamRequest {
            request,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
        };
        let response = self.http.post("chat/completions", &request).await?;

        // Server-sent events: only "data:" lines carry chunks, ended by "data: [DONE]"
        let chunks = sse::data(response.bytes_stream())
            .take_while(|data| ready(!matches!(data, Ok(data) if data == "[DONE]")))
            .map(|data| response::parse(data?.as_bytes()));
        Ok(chunks.boxed())
    }
}
