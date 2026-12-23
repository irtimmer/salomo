//! Merging streamed chunks into a completion.

use crate::messages::{
    ChatCompletion, ChatCompletionChunk, ChatCompletionObject, Choice, ChoiceLogprobs, ChunkChoice,
    Delta, FunctionCall, FunctionType, Message, Role, ToolCall, ToolCallDelta,
};

impl ChatCompletion {
    /// Starts a completion from the first chunk of a stream.
    pub fn from_chunk(chunk: &ChatCompletionChunk) -> Self {
        let mut completion = Self {
            id: chunk.id.clone(),
            object: ChatCompletionObject::ChatCompletion,
            created: chunk.created,
            model: chunk.model.clone(),
            choices: Vec::new(),
            usage: None,
        };
        completion.append_chunk(chunk);
        completion
    }

    /// Merges a following chunk of the stream.
    pub fn append_chunk(&mut self, chunk: &ChatCompletionChunk) {
        for chunk_choice in &chunk.choices {
            self.choice_mut(chunk_choice.index)
                .append_chunk_choice(chunk_choice);
        }
        if let Some(usage) = &chunk.usage {
            self.usage = Some(usage.clone());
        }
    }

    /// The choice with `index`, created if missing; choices stay sorted by index.
    fn choice_mut(&mut self, index: u32) -> &mut Choice {
        let position = match self.choices.binary_search_by_key(&index, |c| c.index) {
            Ok(position) => position,
            Err(position) => {
                let message = Message {
                    role: Role::Assistant,
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                };
                let choice = Choice {
                    index,
                    message,
                    finish_reason: None,
                    logprobs: None,
                };
                self.choices.insert(position, choice);
                position
            }
        };
        &mut self.choices[position]
    }
}

impl Choice {
    fn append_chunk_choice(&mut self, chunk_choice: &ChunkChoice) {
        self.message.apply_delta(&chunk_choice.delta);
        if let Some(logprobs) = &chunk_choice.logprobs {
            self.logprobs.get_or_insert_default().append(logprobs);
        }
        if let Some(finish_reason) = chunk_choice.finish_reason {
            self.finish_reason = Some(finish_reason);
        }
    }
}

impl ChoiceLogprobs {
    fn append(&mut self, other: &Self) {
        if let Some(content) = &other.content {
            let tokens = self.content.get_or_insert_default();
            tokens.extend_from_slice(content);
        }
        if let Some(refusal) = &other.refusal {
            let tokens = self.refusal.get_or_insert_default();
            tokens.extend_from_slice(refusal);
        }
    }
}

impl Message {
    /// Merges a streamed delta into this message.
    pub fn apply_delta(&mut self, delta: &Delta) {
        if let Some(role) = delta.role {
            self.role = role;
        }
        if let Some(content) = &delta.content {
            self.content.get_or_insert_default().push_str(content);
        }
        if let Some(reasoning) = &delta.reasoning_content {
            self.reasoning_content
                .get_or_insert_default()
                .push_str(reasoning);
        }
        for tool_call_delta in delta.tool_calls.iter().flatten() {
            self.apply_tool_call_delta(tool_call_delta);
        }
    }

    fn apply_tool_call_delta(&mut self, delta: &ToolCallDelta) {
        // The delta index is the tool call's position in the final list.
        let tool_calls = self.tool_calls.get_or_insert_default();
        let index = delta.index as usize;
        if tool_calls.len() <= index {
            tool_calls.resize_with(index + 1, || ToolCall {
                id: String::new(),
                r#type: FunctionType::Function,
                function: FunctionCall {
                    name: String::new(),
                    arguments: String::new(),
                },
            });
        }
        let tool_call = &mut tool_calls[index];

        if let Some(id) = &delta.id {
            tool_call.id.clone_from(id);
        }
        if let Some(r#type) = delta.r#type {
            tool_call.r#type = r#type;
        }
        if let Some(function) = &delta.function {
            if let Some(name) = &function.name {
                tool_call.function.name.clone_from(name);
            }
            if let Some(arguments) = &function.arguments {
                tool_call.function.arguments.push_str(arguments);
            }
        }
    }
}
