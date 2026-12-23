use std::env;
use std::future::ready;
use std::time::Duration;

use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderValue};
use serde::Serialize;

use super::{ChunkStream, LlmProvider};
use crate::messages::{ChatCompletion, ChatCompletionRequest};
use crate::{DEFAULT_TIMEOUT, Error, Result, sse};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Provider for the OpenAI chat completions API, or any compatible server.
#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    client: reqwest::Client,
    base_url: String,
}

impl OpenAIProvider {
    /// Creates a provider.
    ///
    /// `base_url` falls back to `OPENAI_BASE_URL`, then to the OpenAI API.
    /// `api_key` falls back to `OPENAI_API_KEY` only when `None`; pass
    /// `Some("")` to send no `Authorization` header. A `timeout` of `None`
    /// disables the request timeout.
    pub fn new(
        base_url: Option<&str>,
        api_key: Option<&str>,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let base_url = non_empty(base_url.map(str::to_owned))
            .or_else(|| non_empty(env::var("OPENAI_BASE_URL").ok()))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        let api_key = match api_key {
            Some(key) => Some(key.to_owned()),
            None => env::var("OPENAI_API_KEY").ok(),
        };

        let mut headers = HeaderMap::new();
        if let Some(key) = non_empty(api_key) {
            let mut value = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| Error::InvalidApiKey)?;
            value.set_sensitive(true);
            headers.insert(AUTHORIZATION, value);
        }

        let mut builder = reqwest::Client::builder().default_headers(headers);
        if let Some(timeout) = timeout {
            builder = builder.timeout(timeout);
        }

        Ok(Self {
            client: builder.build()?,
            base_url: base_url.trim_end_matches('/').to_owned(),
        })
    }

    /// Creates a provider configured from the environment with the default timeout.
    pub fn from_env() -> Result<Self> {
        Self::new(None, None, Some(DEFAULT_TIMEOUT))
    }

    /// Posts `body` as JSON to `path` below the base URL.
    pub(super) async fn post(
        &self,
        path: &str,
        body: &(impl Serialize + Sync),
    ) -> Result<reqwest::Response> {
        let url = format!("{}/{path}", self.base_url);
        let response = self.client.post(url).json(body).send().await?;
        Ok(response.error_for_status()?)
    }
}

impl LlmProvider for OpenAIProvider {
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        if request.stream {
            return Err(Error::UnexpectedStream);
        }

        let response = self.post("chat/completions", request).await?;
        let body = response.bytes().await?;
        Ok(serde_json::from_slice(&body)?)
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        if !request.stream {
            return Err(Error::StreamNotSet);
        }

        let response = self.post("chat/completions", request).await?;

        // Server-sent events: only "data:" lines carry chunks, ended by "data: [DONE]"
        let chunks = sse::data(response.bytes_stream())
            .take_while(|data| ready(!matches!(data, Ok(data) if data == "[DONE]")))
            .map(|data| Ok(serde_json::from_str(&data?)?));
        Ok(chunks.boxed())
    }
}

pub(crate) fn non_empty(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.is_empty())
}
