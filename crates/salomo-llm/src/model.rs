// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::sync::Arc;

use serde_json::Value;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse, Question};
use crate::messages::{ChatCompletion, ChatCompletionRequest, CompletionOptions, Message};
use crate::provider::{ChunkStream, DecisionProvider, LlmProvider};
use crate::settings::ModelSettings;

/// A model of a provider, which can be shared with other models.
#[derive(Clone)]
pub struct ChatModel {
    provider: Arc<dyn LlmProvider>,
    model: String,
    settings: ModelSettings,
}

impl ChatModel {
    pub fn new(provider: Arc<dyn LlmProvider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            settings: ModelSettings::default(),
        }
    }

    /// Sets how the model generates its replies, where a request does not.
    pub fn with_settings(mut self, settings: ModelSettings) -> Self {
        self.settings = settings;
        self
    }

    pub fn settings(&self) -> &ModelSettings {
        &self.settings
    }

    pub async fn completion(
        &self,
        messages: impl IntoIterator<Item = impl Into<Arc<Message>>>,
        options: CompletionOptions,
    ) -> Result<ChatCompletion> {
        let request = self.request(messages, options);
        self.provider.completion(&request).await
    }

    /// Streams the completion; merge the chunks with [`ChatCompletion::append_chunk`].
    pub async fn stream(
        &self,
        messages: impl IntoIterator<Item = impl Into<Arc<Message>>>,
        options: CompletionOptions,
    ) -> Result<ChunkStream> {
        let request = self.request(messages, options);
        self.provider.stream(&request).await
    }

    fn request(
        &self,
        messages: impl IntoIterator<Item = impl Into<Arc<Message>>>,
        options: CompletionOptions,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: self.model.clone(),
            messages: messages.into_iter().collect(),
            options: CompletionOptions {
                settings: options.settings.or(&self.settings),
                ..options
            },
        }
    }
}

/// A model answering questions about a state with probabilities.
#[derive(Clone)]
pub struct DecisionModel {
    provider: Arc<dyn DecisionProvider>,
    model: Option<String>,
}

impl DecisionModel {
    /// Without a `model` the server decides which one answers.
    pub fn new(provider: Arc<dyn DecisionProvider>, model: Option<String>) -> Self {
        Self { provider, model }
    }

    /// Answers the named `questions` about `state`; `files` are data URLs of
    /// images or audio that belong to it.
    pub async fn decide<N: Into<String>>(
        &self,
        state: impl Into<Value>,
        questions: impl IntoIterator<Item = (N, Question)>,
        files: Vec<String>,
    ) -> Result<DecisionResponse> {
        let request = DecisionRequest {
            model: self.model.clone(),
            state: state.into(),
            questions: questions
                .into_iter()
                .map(|(name, question)| (name.into(), question))
                .collect(),
            files,
        };
        self.provider.decide(&request).await
    }
}
