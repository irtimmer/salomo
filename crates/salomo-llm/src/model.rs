//! Chat model bound to a provider.

use crate::Result;
use crate::messages::{ChatCompletion, ChatCompletionRequest, Message};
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

    pub async fn completion(&self, messages: &[Message]) -> Result<ChatCompletion> {
        self.provider
            .completion(&ChatCompletionRequest::new(&self.model, messages.to_vec()))
            .await
    }
}
