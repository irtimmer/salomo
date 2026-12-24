// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::future::ready;

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use reqwest::header::{AUTHORIZATION, HeaderName};
use serde::Serialize;

use super::builder::{Api, ProviderBuilder};
use super::{ChunkStream, LlmProvider, response};
use crate::messages::{ChatCompletion, ChatCompletionRequest};
use crate::{Result, sse};

/// The API key header of OpenAI and compatible servers.
pub(super) const BEARER: (HeaderName, &str) = (AUTHORIZATION, "Bearer ");

/// Provider for the OpenAI chat completions API, or any compatible server.
#[derive(Debug, Clone)]
pub struct OpenAIProvider {
    pub(super) client: Client,
    pub(super) base_url: String,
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
        ProviderBuilder::new(api, |client, base_url| Self { client, base_url })
    }

    pub fn from_env() -> Result<Self> {
        Self::builder().build()
    }
}

#[derive(Serialize)]
struct StreamRequest<'a> {
    #[serde(flatten)]
    request: &'a ChatCompletionRequest,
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
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        let url = format!("{}/chat/completions", self.base_url);
        response::read(self.client.post(url).json(request).send().await?).await
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        let request = StreamRequest {
            request,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
        };
        let url = format!("{}/chat/completions", self.base_url);
        let response = self.client.post(url).json(&request).send().await?;
        let response = response::check(response).await?;

        // Server-sent events: only "data:" lines carry chunks, ended by "data: [DONE]"
        let chunks = sse::data(response.bytes_stream())
            .take_while(|data| ready(!matches!(data, Ok(data) if data == "[DONE]")))
            .map(|data| response::parse(data?.as_bytes()));
        Ok(chunks.boxed())
    }
}
