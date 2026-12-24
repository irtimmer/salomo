//! Models bound to a provider.

use std::sync::Arc;

use serde_json::Value;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse, Question};
use crate::messages::{
    ChatCompletion, ChatCompletionRequest, Message, ResponseFormat, Tool, ToolChoice,
};
use crate::provider::{ChunkStream, DecisionProvider, LlmProvider};
use crate::settings::ModelSettings;

/// Optional settings of a completion request.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompletionOptions<'a> {
    /// Used instead of the settings of the model.
    pub settings: Option<&'a ModelSettings>,
    pub tools: &'a [Tool],
    pub tool_choice: Option<&'a ToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<&'a ResponseFormat>,
    /// Return the log probabilities of the generated tokens.
    pub logprobs: bool,
}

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

    /// Sets how the model generates its replies, unless a request has settings
    /// of its own.
    pub fn with_settings(mut self, settings: ModelSettings) -> Self {
        self.settings = settings;
        self
    }

    pub fn settings(&self) -> &ModelSettings {
        &self.settings
    }

    pub async fn completion(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChatCompletion> {
        let request = self.request(messages, options);
        self.provider.completion(&request).await
    }

    /// Streams the completion; merge the chunks with [`ChatCompletion::from_chunk`]
    /// and [`ChatCompletion::append_chunk`].
    pub async fn stream(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChunkStream> {
        let request = self.request(messages, options);
        self.provider.stream(&request).await
    }

    /// Sends a request made for another model to this one, with the settings of
    /// this one where the request has none.
    pub(crate) async fn send(&self, request: ChatCompletionRequest<'_>) -> Result<ChatCompletion> {
        self.provider.completion(&self.adopt(request)).await
    }

    /// As [`send`](Self::send), streaming the completion.
    pub(crate) async fn send_streaming(
        &self,
        request: ChatCompletionRequest<'_>,
    ) -> Result<ChunkStream> {
        self.provider.stream(&self.adopt(request)).await
    }

    fn adopt<'a>(&self, request: ChatCompletionRequest<'a>) -> ChatCompletionRequest<'a> {
        ChatCompletionRequest {
            model: self.model.clone(),
            settings: request.settings.or(&self.settings),
            ..request
        }
    }

    fn request<'a>(
        &self,
        messages: &'a [Message],
        options: CompletionOptions<'a>,
    ) -> ChatCompletionRequest<'a> {
        ChatCompletionRequest {
            settings: options.settings.unwrap_or(&self.settings).clone(),
            tools: options.tools.into(),
            tool_choice: options.tool_choice.cloned(),
            parallel_tool_calls: options.parallel_tool_calls,
            response_format: options.response_format.cloned(),
            logprobs: options.logprobs.then_some(true),
            ..ChatCompletionRequest::new(&self.model, messages)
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
