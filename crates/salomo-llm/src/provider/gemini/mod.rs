//! Google Gemini API (generateContent), converted to and from the OpenAI
//! chat completion messages.

mod wire;

use std::collections::HashMap;
use std::env;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value};

use self::wire::{
    Candidate, Content, FunctionCallingConfig, FunctionCallingMode, FunctionDeclaration,
    FunctionResponse, GenerateContentRequest, GenerateContentResponse, GenerationConfig, Part,
    ThinkingConfig, ThinkingLevel, ToolConfig, UsageMetadata,
};
use super::openai::non_empty;
use super::{ChunkStream, LlmProvider, response};
use crate::messages::{
    ChatCompletion, ChatCompletionChunk, ChatCompletionChunkObject, ChatCompletionRequest,
    ChunkChoice, CompletionTokensDetails, Delta, FinishReason, FunctionCallDelta, FunctionType,
    Message, PromptTokensDetails, ResponseFormat, Role, ToolCallDelta, ToolChoice, Usage,
};
use crate::settings::ReasoningEffort;
use crate::{DEFAULT_TIMEOUT, Error, Result, sse};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Gemini 3 rejects a function call in the history without its thought
/// signature. Signatures received from the API are remembered per tool call
/// id; for calls not made through this provider (e.g. history from another
/// model) Google documents this value to skip validation.
const DUMMY_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Thought signatures by tool call id, shared with running streams.
type Signatures = Arc<Mutex<HashMap<String, String>>>;

/// Provider for the Google Gemini API.
#[derive(Debug, Clone)]
pub struct GeminiProvider {
    client: reqwest::Client,
    base_url: String,
    include_thoughts: bool,
    thought_signatures: Signatures,
}

impl GeminiProvider {
    /// Creates a provider.
    ///
    /// `base_url` falls back to `GEMINI_BASE_URL`, then to the Gemini API.
    /// `api_key` falls back to `GEMINI_API_KEY`, then `GOOGLE_API_KEY`, only
    /// when `None`. A `timeout` of `None` disables the request timeout.
    pub fn new(
        base_url: Option<&str>,
        api_key: Option<&str>,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let base_url = non_empty(base_url.map(str::to_owned))
            .or_else(|| non_empty(env::var("GEMINI_BASE_URL").ok()))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        let api_key = match api_key {
            Some(key) => Some(key.to_owned()),
            None => non_empty(env::var("GEMINI_API_KEY").ok())
                .or_else(|| env::var("GOOGLE_API_KEY").ok()),
        };

        let mut headers = HeaderMap::new();
        if let Some(key) = non_empty(api_key) {
            let mut value = HeaderValue::from_str(&key).map_err(|_| Error::InvalidApiKey)?;
            value.set_sensitive(true);
            headers.insert(HeaderName::from_static("x-goog-api-key"), value);
        }

        let mut builder = reqwest::Client::builder().default_headers(headers);
        if let Some(timeout) = timeout {
            builder = builder.timeout(timeout);
        }

        Ok(Self {
            client: builder.build()?,
            base_url: base_url.trim_end_matches('/').to_owned(),
            include_thoughts: true,
            thought_signatures: Signatures::default(),
        })
    }

    /// Creates a provider configured from the environment with the default timeout.
    pub fn from_env() -> Result<Self> {
        Self::new(None, None, Some(DEFAULT_TIMEOUT))
    }

    /// Whether to ask for thought summaries, returned as reasoning; on by default.
    pub fn include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = include_thoughts;
        self
    }

    fn url(&self, model: &str, method: &str) -> String {
        format!("{}/models/{model}:{method}", self.base_url)
    }

    // Request conversion

    fn convert_request(&self, request: &ChatCompletionRequest) -> GenerateContentRequest {
        let system: Vec<Part> = request
            .messages
            .iter()
            .filter(|m| m.role == Role::System)
            .filter_map(|m| m.content.clone().filter(|c| !c.is_empty()))
            .map(|text| Part {
                text: Some(text),
                ..Default::default()
            })
            .collect();

        let tools = request
            .tools
            .as_ref()
            .filter(|t| !t.is_empty())
            .map(|tools| {
                let function_declarations = tools
                    .iter()
                    .map(|tool| FunctionDeclaration {
                        name: tool.function.name.clone(),
                        description: tool.function.description.clone(),
                        parameters_json_schema: tool.function.parameters.clone(),
                    })
                    .collect();
                vec![wire::Tool {
                    function_declarations,
                }]
            });

        let tool_config = request.tool_choice.as_ref().map(|choice| ToolConfig {
            function_calling_config: convert_tool_choice(choice),
        });

        let mut generation_config = GenerationConfig {
            max_output_tokens: request.settings.max_tokens,
            temperature: request.settings.temperature,
            thinking_config: ThinkingConfig {
                include_thoughts: self.include_thoughts,
                thinking_level: request.settings.reasoning_effort.map(thinking_level),
            },
            extra: request.settings.extra.clone(),
            ..Default::default()
        };
        let schema = match &request.response_format {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonObject { schema }) => Some(schema.clone()),
            Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.clone()),
        };
        if let Some(schema) = schema {
            generation_config.response_mime_type = Some("application/json".to_owned());
            generation_config.response_json_schema = schema;
        }

        GenerateContentRequest {
            contents: self.convert_messages(&request.messages),
            system_instruction: (!system.is_empty()).then_some(Content {
                role: None,
                parts: system,
            }),
            tools,
            tool_config,
            generation_config,
        }
    }

    fn convert_messages(&self, messages: &[Message]) -> Vec<Content> {
        let signatures = self
            .thought_signatures
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut contents: Vec<Content> = Vec::new();
        // functionResponse requires the name of the function called
        let mut tool_names: HashMap<&str, &str> = HashMap::new();

        for message in messages {
            let mut parts = Vec::new();
            let role = match message.role {
                // Sent as systemInstruction
                Role::System => continue,
                Role::User => {
                    parts.push(text_part(message.content.clone().unwrap_or_default()));
                    wire::Role::User
                }
                Role::Assistant => {
                    // Reasoning is not sent back: Gemini only accepts its own thoughts via signatures
                    if let Some(content) = message.content.as_ref().filter(|c| !c.is_empty()) {
                        parts.push(text_part(content.clone()));
                    }
                    for (i, call) in message.tool_calls.iter().flatten().enumerate() {
                        tool_names.insert(&call.id, &call.function.name);
                        let signature = signatures
                            .get(&call.id)
                            .cloned()
                            .or_else(|| (i == 0).then(|| DUMMY_THOUGHT_SIGNATURE.to_owned()));
                        parts.push(Part {
                            function_call: Some(wire::FunctionCall {
                                id: Some(call.id.clone()),
                                name: call.function.name.clone(),
                                args: Some(parse_arguments(&call.function.arguments)),
                            }),
                            thought_signature: signature,
                            ..Default::default()
                        });
                    }
                    wire::Role::Model
                }
                Role::Tool => {
                    let id = message.tool_call_id.as_deref().unwrap_or_default();
                    parts.push(Part {
                        function_response: Some(FunctionResponse {
                            id: Some(id.to_owned()),
                            name: tool_names.get(id).copied().unwrap_or_default().to_owned(),
                            response: tool_response(message.content.as_deref()),
                        }),
                        ..Default::default()
                    });
                    wire::Role::User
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

    fn converter(&self, model: &str) -> Converter {
        Converter {
            signatures: Arc::clone(&self.thought_signatures),
            id: unique_id("chatcmpl-"),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs() as i64),
            model: model.to_owned(),
            tool_call_count: HashMap::new(),
        }
    }
}

impl LlmProvider for GeminiProvider {
    async fn completion(&self, request: &ChatCompletionRequest) -> Result<ChatCompletion> {
        if request.stream {
            return Err(Error::UnexpectedStream);
        }

        let response = self
            .client
            .post(self.url(&request.model, "generateContent"))
            .json(&self.convert_request(request))
            .send()
            .await?;
        let response = response::check(response).await?;
        let response = response::parse(&response.bytes().await?)?;
        let chunk = self.converter(&request.model).convert(response);
        Ok(ChatCompletion::from_chunk(&chunk))
    }

    async fn stream(&self, request: &ChatCompletionRequest) -> Result<ChunkStream> {
        if !request.stream {
            return Err(Error::StreamNotSet);
        }

        let response = self
            .client
            .post(self.url(&request.model, "streamGenerateContent?alt=sse"))
            .json(&self.convert_request(request))
            .send()
            .await?;
        let response = response::check(response).await?;

        // Server-sent events: each "data:" line is a partial GenerateContentResponse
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
    signatures: Signatures,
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
            // Prompt rejected, no candidates are generated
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
            object: ChatCompletionChunkObject::ChatCompletionChunk,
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
                let id = call.id.unwrap_or_else(|| unique_id("call_"));
                if let Some(signature) = part.thought_signature {
                    self.signatures
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(id.clone(), signature);
                }

                let count = self.tool_call_count.entry(index).or_default();
                tool_calls.push(ToolCallDelta {
                    index: *count,
                    id: Some(id),
                    r#type: Some(FunctionType::Function),
                    function: Some(FunctionCallDelta {
                        name: Some(call.name),
                        arguments: Some(Value::Object(call.args.unwrap_or_default()).to_string()),
                    }),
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

/// Arguments are model generated and may be invalid; Gemini requires an object.
fn parse_arguments(arguments: &str) -> Map<String, Value> {
    match serde_json::from_str(arguments) {
        Ok(Value::Object(args)) => args,
        _ => Map::new(),
    }
}

/// Gemini requires an object as function response; anything else is wrapped.
fn tool_response(content: Option<&str>) -> Map<String, Value> {
    let value = match content.filter(|c| !c.is_empty()) {
        None => Value::Null,
        Some(content) => {
            serde_json::from_str(content).unwrap_or_else(|_| Value::String(content.to_owned()))
        }
    };
    match value {
        Value::Object(object) => object,
        value => Map::from_iter([("result".to_owned(), value)]),
    }
}

/// An id unique within this process, for completions and tool calls without one.
fn unique_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}{nanos:x}{count:x}")
}
