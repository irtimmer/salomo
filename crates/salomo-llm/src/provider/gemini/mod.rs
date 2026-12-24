// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Google Gemini API (generateContent), converted to and from the OpenAI
//! chat completion messages.

mod wire;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::StreamExt;
use reqwest::Client;
use reqwest::header::HeaderName;
use serde_json::{Map, Value, json};
use uuid::Uuid;

use self::wire::{
    Candidate, Content, FunctionCallingConfig, FunctionCallingMode, FunctionDeclaration,
    FunctionResponse, GenerateContentRequest, GenerateContentResponse, GenerationConfig, Part,
    ThinkingConfig, ThinkingLevel, ToolConfig, UsageMetadata,
};
use super::builder::{Api, ProviderBuilder};
use super::{ChunkStream, LlmProvider, response};
use crate::messages::{
    ChatCompletion, ChatCompletionChunk, ChatCompletionRequest, ChunkChoice,
    CompletionTokensDetails, ContentPart, Delta, FinishReason, FunctionCallDelta, FunctionType,
    Message, MessageContent, PromptTokensDetails, ResponseFormat, Role, ToolCallDelta, ToolChoice,
    Usage,
};
use crate::settings::ReasoningEffort;
use crate::{Result, sse};

/// Gemini 3 rejects a function call in the history without its thought
/// signature. For calls without one (e.g. history from another model) Google
/// documents this value to skip validation.
const DUMMY_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

#[derive(Debug, Clone)]
pub struct GeminiProvider {
    client: Client,
    base_url: String,
    include_thoughts: bool,
}

impl GeminiProvider {
    /// Builds a provider. The environment variables are `GEMINI_BASE_URL` and
    /// `GEMINI_API_KEY`, or else `GOOGLE_API_KEY`.
    pub fn builder() -> ProviderBuilder<Self> {
        let api = Api {
            base_url: "https://generativelanguage.googleapis.com/v1beta",
            base_url_env: "GEMINI_BASE_URL",
            api_key_env: &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            api_key_header: (HeaderName::from_static("x-goog-api-key"), ""),
        };
        ProviderBuilder::new(api, |client, base_url| Self {
            client,
            base_url,
            include_thoughts: true,
        })
    }

    pub fn from_env() -> Result<Self> {
        Self::builder().build()
    }

    /// Whether to ask for thought summaries, returned as reasoning; on by default.
    pub fn include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = include_thoughts;
        self
    }

    async fn post(
        &self,
        request: &ChatCompletionRequest,
        method: &str,
    ) -> Result<reqwest::Response> {
        let url = format!("{}/models/{}:{method}", self.base_url, request.model);
        let body = self.convert_request(request);
        Ok(self.client.post(url).json(&body).send().await?)
    }

    fn convert_request(&self, request: &ChatCompletionRequest) -> GenerateContentRequest {
        let options = &request.options;
        let system: Vec<Part> = request
            .messages
            .iter()
            .flat_map(|message| match &**message {
                Message::System { content } => content_parts(content),
                _ => Vec::new(),
            })
            .collect();

        let function_declarations: Vec<_> = options
            .tools
            .iter()
            .map(|tool| FunctionDeclaration {
                name: tool.function.name.clone(),
                description: tool.function.description.clone(),
                parameters_json_schema: tool.function.parameters.clone(),
            })
            .collect();

        let tool_config = options.tool_choice.as_ref().map(|choice| ToolConfig {
            function_calling_config: convert_tool_choice(choice),
        });

        let mut generation_config = GenerationConfig {
            max_output_tokens: options.settings.max_tokens,
            temperature: options.settings.temperature,
            thinking_config: ThinkingConfig {
                include_thoughts: self.include_thoughts,
                thinking_level: options.settings.reasoning_effort.map(thinking_level),
            },
            extra: options.settings.extra.clone(),
            ..Default::default()
        };
        let schema = match &options.response_format {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonObject { schema }) => Some(schema.clone()),
            Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.clone()),
        };
        if let Some(schema) = schema {
            generation_config.response_mime_type = Some("application/json".to_owned());
            generation_config.response_json_schema = schema;
        }

        GenerateContentRequest {
            contents: convert_messages(&request.messages),
            system_instruction: (!system.is_empty()).then_some(Content {
                role: None,
                parts: system,
            }),
            tools: (!function_declarations.is_empty()).then(|| {
                vec![wire::Tool {
                    function_declarations,
                }]
            }),
            tool_config,
            generation_config,
        }
    }

    fn converter(&self, model: &str) -> Converter {
        Converter {
            id: format!("chatcmpl-{}", Uuid::new_v4()),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs() as i64),
            model: model.to_owned(),
            tool_call_count: HashMap::new(),
        }
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        let response = self.post(request, "generateContent").await?;
        let response = response::read(response).await?;
        let mut completion = ChatCompletion::default();
        completion.append_chunk(&self.converter(&request.model).convert(response));
        Ok(completion)
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        let response = self.post(request, "streamGenerateContent?alt=sse").await?;
        let response = response::check(response).await?;

        let mut converter = self.converter(&request.model);
        let chunks = sse::data(response.bytes_stream()).map(move |data| {
            let response = response::parse(data?.as_bytes())?;
            Ok(converter.convert(response))
        });
        Ok(chunks.boxed())
    }
}

/// Converts the responses of one completion to chunks, keeping track of tool
/// call indices.
struct Converter {
    id: String,
    created: i64,
    model: String,
    /// Tool calls so far, by candidate index.
    tool_call_count: HashMap<u32, u32>,
}

impl Converter {
    fn convert(&mut self, response: GenerateContentResponse) -> ChatCompletionChunk {
        let mut choices: Vec<_> = response
            .candidates
            .into_iter()
            .map(|candidate| self.convert_candidate(candidate))
            .collect();
        let blocked = response
            .prompt_feedback
            .is_some_and(|f| f.block_reason.is_some());
        if choices.is_empty() && blocked {
            choices.push(ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some(Role::Assistant),
                    ..Default::default()
                },
                finish_reason: Some(FinishReason::ContentFilter),
                logprobs: None,
            });
        }

        ChatCompletionChunk {
            id: response.response_id.unwrap_or_else(|| self.id.clone()),
            created: self.created,
            model: response.model_version.unwrap_or_else(|| self.model.clone()),
            choices,
            usage: response.usage_metadata.map(convert_usage),
        }
    }

    fn convert_candidate(&mut self, candidate: Candidate) -> ChunkChoice {
        let index = candidate.index;
        let mut content: Option<String> = None;
        let mut reasoning: Option<String> = None;
        let mut tool_calls = Vec::new();

        for part in candidate.content.into_iter().flat_map(|c| c.parts) {
            if let Some(call) = part.function_call {
                let id = call
                    .id
                    .unwrap_or_else(|| format!("call_{}", Uuid::new_v4()));
                let count = self.tool_call_count.entry(index).or_default();
                tool_calls.push(ToolCallDelta {
                    index: *count,
                    id: Some(id),
                    r#type: Some(FunctionType::Function),
                    function: Some(FunctionCallDelta {
                        name: Some(call.name),
                        arguments: Some(Value::Object(call.args.unwrap_or_default()).to_string()),
                    }),
                    extra_content: part
                        .thought_signature
                        .map(|signature| json!({ "google": { "thought_signature": signature } })),
                });
                *count += 1;
            } else if let Some(text) = part.text {
                let target = if part.thought == Some(true) {
                    &mut reasoning
                } else {
                    &mut content
                };
                target.get_or_insert_default().push_str(&text);
            }
        }

        let finish_reason = candidate.finish_reason.map(|reason| {
            if self.tool_call_count.get(&index).is_some_and(|&n| n > 0) {
                FinishReason::ToolCalls
            } else {
                convert_finish_reason(&reason)
            }
        });

        ChunkChoice {
            index,
            delta: Delta {
                role: Some(Role::Assistant),
                content,
                reasoning_content: reasoning,
                tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
            },
            finish_reason,
            logprobs: None,
        }
    }
}

fn convert_messages(messages: &[Arc<Message>]) -> Vec<Content> {
    let mut contents: Vec<Content> = Vec::new();
    // functionResponse requires the name of the function called
    let mut tool_names: HashMap<&str, &str> = HashMap::new();

    for message in messages {
        let (role, parts) = match &**message {
            Message::System { .. } => continue,
            Message::User { content } => (wire::Role::User, content_parts(content)),
            Message::Assistant(message) => {
                // Reasoning is not sent back: Gemini only accepts its own thoughts via signatures
                let content = message.content.clone().filter(|c| !c.is_empty());
                let mut parts: Vec<_> = content.map(text_part).into_iter().collect();
                for (i, call) in message.tool_calls.iter().flatten().enumerate() {
                    // Generated by a model, so they may be invalid; Gemini requires an object
                    let args = match call.function.parse_arguments() {
                        Ok(Value::Object(args)) => args,
                        _ => Map::new(),
                    };
                    tool_names.insert(&call.id, &call.function.name);
                    let signature = call
                        .extra_content
                        .as_ref()
                        .and_then(|extra| extra["google"]["thought_signature"].as_str())
                        .or((i == 0).then_some(DUMMY_THOUGHT_SIGNATURE));
                    parts.push(Part {
                        function_call: Some(wire::FunctionCall {
                            id: Some(call.id.clone()),
                            name: call.function.name.clone(),
                            args: Some(args),
                        }),
                        thought_signature: signature.map(str::to_owned),
                        ..Default::default()
                    });
                }
                (wire::Role::Model, parts)
            }
            Message::Tool {
                tool_call_id: id,
                content,
            } => {
                let response = FunctionResponse {
                    id: Some(id.clone()),
                    name: tool_names
                        .get(&**id)
                        .copied()
                        .unwrap_or_default()
                        .to_owned(),
                    response: tool_response(&content.text()),
                };
                let part = Part {
                    function_response: Some(response),
                    ..Default::default()
                };
                (wire::Role::User, vec![part])
            }
        };

        if parts.is_empty() {
            continue;
        }
        // Gemini expects alternating turns, e.g. all responses to parallel calls in one content
        match contents.last_mut() {
            Some(last) if last.role == Some(role) => last.parts.extend(parts),
            _ => contents.push(Content {
                role: Some(role),
                parts,
            }),
        }
    }

    contents
}

fn content_parts(content: &MessageContent) -> Vec<Part> {
    match content {
        MessageContent::Text(text) if text.is_empty() => Vec::new(),
        MessageContent::Text(text) => vec![text_part(text.clone())],
        MessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => text_part(text.clone()),
            })
            .collect(),
    }
}

fn text_part(text: String) -> Part {
    Part {
        text: Some(text),
        ..Default::default()
    }
}

fn convert_tool_choice(choice: &ToolChoice) -> FunctionCallingConfig {
    let (mode, allowed_function_names) = match choice {
        ToolChoice::None => (FunctionCallingMode::None, None),
        ToolChoice::Auto => (FunctionCallingMode::Auto, None),
        ToolChoice::Required => (FunctionCallingMode::Any, None),
        ToolChoice::Named(named) => (
            FunctionCallingMode::Any,
            Some(vec![named.function.name.clone()]),
        ),
    };
    FunctionCallingConfig {
        mode,
        allowed_function_names,
    }
}

fn thinking_level(effort: ReasoningEffort) -> ThinkingLevel {
    match effort {
        // Gemini cannot stop thinking, this is the closest
        ReasoningEffort::None | ReasoningEffort::Minimal => ThinkingLevel::Minimal,
        ReasoningEffort::Low => ThinkingLevel::Low,
        ReasoningEffort::Medium => ThinkingLevel::Medium,
        ReasoningEffort::High => ThinkingLevel::High,
        ReasoningEffort::XHigh => ThinkingLevel::XHigh,
    }
}

fn convert_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" | "IMAGE_SAFETY" => {
            FinishReason::ContentFilter
        }
        _ => FinishReason::Stop,
    }
}

fn convert_usage(metadata: UsageMetadata) -> Usage {
    // OpenAI counts reasoning as part of the completion tokens, Gemini reports them separately
    let completion = metadata.candidates_token_count + metadata.thoughts_token_count;
    let total = match metadata.total_token_count {
        0 => metadata.prompt_token_count + completion,
        total => total,
    };
    Usage {
        prompt_tokens: metadata.prompt_token_count,
        completion_tokens: completion,
        total_tokens: total,
        prompt_tokens_details: Some(PromptTokensDetails {
            cached_tokens: metadata.cached_content_token_count,
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            reasoning_tokens: metadata.thoughts_token_count,
        }),
    }
}

/// Gemini requires an object as function response; anything else is wrapped.
fn tool_response(content: &str) -> Map<String, Value> {
    let value = match content {
        "" => Value::Null,
        content => {
            serde_json::from_str(content).unwrap_or_else(|_| Value::String(content.to_owned()))
        }
    };
    match value {
        Value::Object(object) => object,
        value => Map::from_iter([("result".to_owned(), value)]),
    }
}
