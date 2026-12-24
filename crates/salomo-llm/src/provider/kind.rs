//! Providers chosen at runtime.

use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use super::{GeminiProvider, LlamaCppProvider, LlmProvider, OpenAIProvider};
use crate::Result;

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
    pub fn provider_from_env(self) -> Result<Arc<dyn LlmProvider>> {
        Ok(match self {
            Self::OpenAI => Arc::new(OpenAIProvider::from_env()?),
            Self::LlamaCpp => Arc::new(LlamaCppProvider::from_env()?),
            Self::Gemini => Arc::new(GeminiProvider::from_env()?),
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
