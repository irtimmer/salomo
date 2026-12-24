//! Providers chosen at runtime.

use std::fmt;
use std::str::FromStr;

use futures::future::BoxFuture;

use super::{ChunkStream, GeminiProvider, LlamaCppProvider, LlmProvider, OpenAIProvider};
use crate::Result;
use crate::messages::{ChatCompletion, ChatCompletionRequest};

/// [`LlmProvider`] usable as `dyn`, implemented for every provider.
pub trait DynProvider: Send + Sync {
    fn completion<'a>(
        &'a self,
        request: &'a ChatCompletionRequest<'a>,
    ) -> BoxFuture<'a, Result<ChatCompletion>>;

    fn stream<'a>(
        &'a self,
        request: &'a ChatCompletionRequest<'a>,
    ) -> BoxFuture<'a, Result<ChunkStream>>;
}

impl<P: LlmProvider> DynProvider for P {
    fn completion<'a>(
        &'a self,
        request: &'a ChatCompletionRequest<'a>,
    ) -> BoxFuture<'a, Result<ChatCompletion>> {
        Box::pin(LlmProvider::completion(self, request))
    }

    fn stream<'a>(
        &'a self,
        request: &'a ChatCompletionRequest<'a>,
    ) -> BoxFuture<'a, Result<ChunkStream>> {
        Box::pin(LlmProvider::stream(self, request))
    }
}

/// Any provider, chosen at runtime.
pub type BoxProvider = Box<dyn DynProvider>;

impl LlmProvider for BoxProvider {
    async fn completion(&self, request: &ChatCompletionRequest<'_>) -> Result<ChatCompletion> {
        DynProvider::completion(&**self, request).await
    }

    async fn stream(&self, request: &ChatCompletionRequest<'_>) -> Result<ChunkStream> {
        DynProvider::stream(&**self, request).await
    }
}

/// The kinds of provider, named as in `<provider>/<model>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProviderKind {
    OpenAI,
    LlamaCpp,
    Gemini,
}

impl ProviderKind {
    pub const ALL: [Self; 3] = [Self::OpenAI, Self::LlamaCpp, Self::Gemini];

    pub fn name(self) -> &'static str {
        match self {
            Self::OpenAI => "openai",
            Self::LlamaCpp => "llamacpp",
            Self::Gemini => "gemini",
        }
    }

    /// Creates a provider of this kind configured from the environment.
    pub fn provider_from_env(self) -> Result<BoxProvider> {
        Ok(match self {
            Self::OpenAI => Box::new(OpenAIProvider::from_env()?),
            Self::LlamaCpp => Box::new(LlamaCppProvider::from_env()?),
            Self::Gemini => Box::new(GeminiProvider::from_env()?),
        })
    }
}

impl fmt::Display for ProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The name is not one of [`ProviderKind::ALL`].
#[derive(Debug, Clone, thiserror::Error)]
#[error("unknown provider {0:?}, expected one of: openai, llamacpp, gemini")]
pub struct UnknownProvider(pub String);

impl FromStr for ProviderKind {
    type Err = UnknownProvider;

    fn from_str(name: &str) -> Result<Self, UnknownProvider> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.name() == name)
            .ok_or_else(|| UnknownProvider(name.to_owned()))
    }
}
