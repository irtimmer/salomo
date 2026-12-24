// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::Arc;

use strum::{Display, EnumString, VariantNames};

use super::{GeminiProvider, LlamaCppProvider, LlmProvider, OpenAIProvider};
use crate::Result;

/// The kinds of provider, named as in `<provider>/<model>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Display, EnumString, VariantNames)]
#[strum(serialize_all = "lowercase")]
pub enum ProviderKind {
    OpenAI,
    LlamaCpp,
    Gemini,
}

impl ProviderKind {
    pub const NAMES: &[&str] = Self::VARIANTS;

    pub fn provider_from_env(self) -> Result<Arc<dyn LlmProvider>> {
        Ok(match self {
            Self::OpenAI => Arc::new(OpenAIProvider::from_env()?),
            Self::LlamaCpp => Arc::new(LlamaCppProvider::from_env()?),
            Self::Gemini => Arc::new(GeminiProvider::from_env()?),
        })
    }
}
