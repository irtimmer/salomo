//! Chat model bound to a provider.

use crate::Result;
use crate::messages::{
    ChatCompletion, ChatCompletionRequest, Message, ResponseFormat, Tool, ToolChoice,
};
use crate::provider::{ChunkStream, LlmProvider};

/// Optional settings of a completion request.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompletionOptions<'a> {
    pub tools: &'a [Tool],
    pub tool_choice: Option<&'a ToolChoice>,
    pub parallel_tool_calls: Option<bool>,
    pub response_format: Option<&'a ResponseFormat>,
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

    fn request(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
        stream: bool,
    ) -> ChatCompletionRequest {
        ChatCompletionRequest {
            stream,
            // some servers reject an empty tools list
            tools: (!options.tools.is_empty()).then(|| options.tools.to_vec()),
            tool_choice: options.tool_choice.cloned(),
            parallel_tool_calls: options.parallel_tool_calls,
            response_format: options.response_format.cloned(),
            ..ChatCompletionRequest::new(&self.model, messages.to_vec())
        }
    }
}
