//! Models bound to a provider.

use serde_json::Value;

use crate::Result;
use crate::decision::{DecisionRequest, DecisionResponse, Question};
use crate::messages::{
    ChatCompletion, ChatCompletionRequest, Message, ResponseFormat, StreamOptions, Tool, ToolChoice,
};
use crate::provider::{ChunkStream, DecisionProvider, LlmProvider};

/// Optional settings of a completion request.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompletionOptions<'a> {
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
}

impl<P: LlmProvider> ChatModel<P> {
    pub fn new(provider: P, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
        }
    }

    pub async fn completion(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChatCompletion> {
        self.send(self.request(messages, options, false)).await
    }

    /// Streams the completion; merge the chunks with [`ChatCompletion::from_chunk`]
    /// and [`ChatCompletion::append_chunk`].
    pub async fn stream(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChunkStream> {
        self.send_streaming(self.request(messages, options, true))
            .await
    }

    /// Sends a request with its `model` replaced by this one.
    pub(crate) async fn send(&self, mut request: ChatCompletionRequest) -> Result<ChatCompletion> {
        request.model.clone_from(&self.model);
        self.provider.completion(&request).await
    }

    /// As [`send`](Self::send), for a request with `stream` set.
    pub(crate) async fn send_streaming(
        &self,
        mut request: ChatCompletionRequest,
    ) -> Result<ChunkStream> {
        request.model.clone_from(&self.model);
        self.provider.stream(&request).await
    }

    fn request(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
        stream: bool,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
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
