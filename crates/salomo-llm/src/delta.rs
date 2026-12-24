// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Merging streamed chunks into a completion.

use crate::messages::{
    AssistantMessage, ChatCompletion, ChatCompletionChunk, Choice, ChoiceLogprobs, ChunkChoice,
    Delta, ToolCall, ToolCallDelta,
};

impl ChatCompletion {
    /// Merges the next chunk of a stream, starting from an empty completion.
    pub fn append_chunk(&mut self, chunk: &ChatCompletionChunk) {
        self.id.clone_from(&chunk.id);
        self.created = chunk.created;
        self.model.clone_from(&chunk.model);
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
                let choice = Choice {
                    index,
                    ..Default::default()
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

impl AssistantMessage {
    pub fn apply_delta(&mut self, delta: &Delta) {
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
            tool_calls.resize_with(index + 1, ToolCall::default);
        }
        let tool_call = &mut tool_calls[index];

        if let Some(id) = &delta.id {
            tool_call.id.clone_from(id);
        }
        if let Some(r#type) = delta.r#type {
            tool_call.r#type = r#type;
        }
        if let Some(extra_content) = &delta.extra_content {
            tool_call.extra_content = Some(extra_content.clone());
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
