//! The HTTP connection of a provider, and building one.

use std::env;
use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::Serialize;

use super::response;
use crate::{DEFAULT_TIMEOUT, Error, Result};

/// How to reach the API of a kind of provider.
pub(super) struct Api {
    pub base_url: &'static str,
    /// The environment variable replacing the base URL.
    pub base_url_env: &'static str,
    /// The environment variables with the API key, in order of preference.
    pub api_key_env: &'static [&'static str],
    /// The name of the header with the API key, and what goes before the key.
    pub api_key_header: (HeaderName, &'static str),
}

/// Builds a provider. What is not set comes from the environment variables of
/// the provider, or else its defaults.
pub struct ProviderBuilder<P> {
    api: Api,
    create: fn(HttpClient) -> P,
    base_url: Option<String>,
    api_key: Option<String>,
    timeout: Option<Duration>,
}

impl<P> ProviderBuilder<P> {
    pub(super) fn new(api: Api, create: fn(HttpClient) -> P) -> Self {
        Self {
            api,
            create,
            base_url: None,
            api_key: None,
            timeout: Some(DEFAULT_TIMEOUT),
        }
    }

    /// The URL of the API including its version, such as
    /// `http://localhost:8080/v1`.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// The API key; an empty one sends no key, also if the environment has one.
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// The time a request may take, [`DEFAULT_TIMEOUT`] by default. `None`
    /// disables the timeout.
    pub fn timeout(mut self, timeout: impl Into<Option<Duration>>) -> Self {
        self.timeout = timeout.into();
        self
    }

    pub fn build(self) -> Result<P> {
        let base_url = self
            .base_url
            .filter(|url| !url.is_empty())
            .or_else(|| env_var(self.api.base_url_env))
            .unwrap_or_else(|| self.api.base_url.to_owned());
        let api_key = self
            .api_key
            .or_else(|| self.api.api_key_env.iter().find_map(|name| env_var(name)))
            .filter(|key| !key.is_empty());

        let mut headers = HeaderMap::new();
        if let Some(key) = api_key {
            let (name, prefix) = self.api.api_key_header;
            let mut value = HeaderValue::from_str(&format!("{prefix}{key}"))
                .map_err(|_| Error::InvalidApiKey)?;
            value.set_sensitive(true);
            headers.insert(name, value);
        }

        let mut client = reqwest::Client::builder().default_headers(headers);
        if let Some(timeout) = self.timeout {
            client = client.timeout(timeout);
        }
        Ok((self.create)(HttpClient {
            client: client.build()?,
            base_url: base_url.trim_end_matches('/').to_owned(),
        }))
    }
}

/// An environment variable, if it is not empty.
fn env_var(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.is_empty())
}

#[derive(Debug, Clone)]
pub(super) struct HttpClient {
    client: reqwest::Client,
    base_url: String,
}

impl HttpClient {
    /// Posts `body` as JSON to `path` below the base URL.
    pub async fn post(
        &self,
        path: &str,
        body: &(impl Serialize + Sync),
    ) -> Result<reqwest::Response> {
        let url = format!("{}/{path}", self.base_url);
        let response = self.client.post(url).json(body).send().await?;
        response::check(response).await
    }
}
