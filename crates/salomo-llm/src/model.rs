//! Chat model bound to a provider.

use crate::Result;
use crate::messages::{ChatCompletion, ChatCompletionRequest, Message, Tool, ToolChoice};
use crate::provider::LlmProvider;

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
        tools: &[Tool],
        tool_choice: Option<ToolChoice>,
        parallel_tool_calls: Option<bool>,
    ) -> Result<ChatCompletion> {
        let request = ChatCompletionRequest {
            // some servers reject an empty tools list
            tools: (!tools.is_empty()).then(|| tools.to_vec()),
            tool_choice,
            parallel_tool_calls,
            ..ChatCompletionRequest::new(&self.model, messages.to_vec())
        };
        self.provider.completion(&request).await
    }
}
