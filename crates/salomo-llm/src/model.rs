//! Models bound to a provider.

use serde_json::Value;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse, Question};
use crate::messages::{
    ChatCompletion, ChatCompletionRequest, Message, ResponseFormat, StreamOptions, Tool, ToolChoice,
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

pub struct ChatModel<P: LlmProvider> {
    provider: P,
    model: String,
    settings: ModelSettings,
}

impl<P: LlmProvider> ChatModel<P> {
    pub fn new(provider: P, model: impl Into<String>) -> Self {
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
        let request = self.request(messages, options, false);
        self.provider.completion(&request).await
    }

    /// Streams the completion; merge the chunks with [`ChatCompletion::from_chunk`]
    /// and [`ChatCompletion::append_chunk`].
    pub async fn stream(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChunkStream> {
        let request = self.request(messages, options, true);
        self.provider.stream(&request).await
    }

    /// Sends a request made for another model to this one, with the settings of
    /// this one where the request has none.
    pub(crate) async fn send(&self, request: ChatCompletionRequest) -> Result<ChatCompletion> {
        self.provider.completion(&self.adopt(request)).await
    }

    /// As [`send`](Self::send), for a request with `stream` set.
    pub(crate) async fn send_streaming(
        &self,
        request: ChatCompletionRequest,
    ) -> Result<ChunkStream> {
        self.provider.stream(&self.adopt(request)).await
    }

    fn adopt(&self, request: ChatCompletionRequest) -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: self.model.clone(),
            settings: request.settings.or(&self.settings),
            ..request
        }
    }

    fn request(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
        stream: bool,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
            settings: options.settings.unwrap_or(&self.settings).clone(),
            stream,
            // Without it servers leave the usage out of the stream
            stream_options: stream.then(StreamOptions::default),
            // some servers reject an empty tools list
            tools: (!options.tools.is_empty()).then(|| options.tools.to_vec()),
            tool_choice: options.tool_choice.cloned(),
            parallel_tool_calls: options.parallel_tool_calls,
            response_format: options.response_format.cloned(),
            logprobs: options.logprobs.then_some(true),
            ..ChatCompletionRequest::new(&self.model, messages.to_vec())
        }
    }
}

/// A model answering questions about a state with probabilities.
pub struct DecisionModel<P: DecisionProvider> {
    provider: P,
    model: Option<String>,
}

impl<P: DecisionProvider> DecisionModel<P> {
    /// Without a `model` the server decides which one answers.
    pub fn new(provider: P, model: Option<String>) -> Self {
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
