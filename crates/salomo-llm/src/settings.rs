// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::skip_serializing_none;

/// How long a model reasons before it answers. Not every model supports every
/// level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

/// How a model generates its replies. What is not set is left to the server.
///
/// ```
/// use salomo_llm::{ModelSettings, ReasoningEffort};
///
/// let settings = ModelSettings::builder()
///     .temperature(0.2)
///     .reasoning_effort(ReasoningEffort::Low)
///     .extra("top_k", 40)
///     .build();
/// ```
#[skip_serializing_none]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelSettings {
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Options of a specific server, sent as they are: as fields of the
    /// request, or for Gemini of its `generationConfig`. They must not repeat
    /// a field that is already sent.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ModelSettings {
    pub fn builder() -> ModelSettingsBuilder {
        ModelSettingsBuilder::default()
    }

    /// Fills in what is not set from `defaults`.
    pub(crate) fn or(mut self, defaults: &Self) -> Self {
        for (name, value) in &defaults.extra {
            self.extra.entry(name).or_insert_with(|| value.clone());
        }
        Self {
            temperature: self.temperature.or(defaults.temperature),
            max_tokens: self.max_tokens.or(defaults.max_tokens),
            reasoning_effort: self.reasoning_effort.or(defaults.reasoning_effort),
            extra: self.extra,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ModelSettingsBuilder {
    settings: ModelSettings,
}

impl ModelSettingsBuilder {
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.settings.temperature = Some(temperature);
        self
    }

    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.settings.max_tokens = Some(max_tokens);
        self
    }

    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.settings.reasoning_effort = Some(effort);
        self
    }

    /// Adds an option of a specific server, see [`ModelSettings::extra`].
    pub fn extra(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.settings.extra.insert(name.into(), value.into());
        self
    }

    pub fn build(self) -> ModelSettings {
        self.settings
    }
}
