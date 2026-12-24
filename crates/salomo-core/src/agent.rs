//! Agent running the model and its tool calls.

use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::FuturesUnordered;
use salomo_llm::{
    ChatCompletion, ChatModel, Choice, CompletionOptions, Delta, LlmProvider, Message,
    ResponseFormat, Tool, Usage,
};
use serde_json::Value;

use crate::middleware::{
    Middleware, ModelEndpoint, ModelNext, ModelRequest, ToolCallRequest, ToolEndpoint, ToolNext,
};
use crate::output::Output;
use crate::tools::{BoxError, ToolResult, ToolSet};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Llm(#[from] salomo_llm::Error),
    #[error("agent did not finish within {0} iterations")]
    MaxIterations(usize),
    #[error("duplicate tool name: {0}")]
    DuplicateTool(String),
    #[error("toolset failed: {0}")]
    ToolSet(BoxError),
    #[error("middleware failed: {0}")]
    Middleware(BoxError),
    #[error("response has no choices")]
    NoChoices,
    #[error("stream ended without any chunks")]
    EmptyStream,
    /// The final reply does not parse into the output type; `content` is the reply.
    #[error("reply does not match the response format: {source}")]
    InvalidOutput {
        content: String,
        source: serde_json::Error,
    },
}

/// The result of a run.
#[derive(Debug)]
pub struct Response<'m, T = String> {
    /// The messages produced during the run: assistant and tool messages.
    pub messages: &'m [Message],
    /// The content of the final reply, parsed into the output type.
    pub output: T,
    /// The tokens used by all replies of the run together; `None` if the
    /// provider did not report any.
    pub usage: Option<Usage>,
}

/// Progress of [`Agent::invoke_streaming`].
#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {
    /// A piece of the reply being streamed, and that reply so far.
    Delta {
        delta: &'a Delta,
        partial: &'a Choice,
    },
    /// A complete reply of the assistant, with its logprobs if asked for.
    Reply(&'a Choice),
    /// The message with the result of a tool call, reported as soon as the tool
    /// finishes: not necessarily in the order of the calls.
    ToolResult(&'a Message),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

const DEFAULT_MAX_ITERATIONS: usize = 20;

/// An agent answering with `O`: plain text by default, see [`Agent::with_output`].
pub struct Agent<P: LlmProvider, C: Sync = (), O = String> {
    model: ChatModel<P>,
    system_prompt: Option<Message>,
    toolsets: Vec<Box<dyn ToolSet<C>>>,
    tools: Vec<Tool>,
    routes: HashMap<String, usize>,
    middlewares: Vec<Box<dyn Middleware<C>>>,
    max_iterations: usize,
    response_format: Option<ResponseFormat>,
    logprobs: bool,
    output: PhantomData<fn() -> O>,
}

impl<P: LlmProvider, C: Sync> Agent<P, C> {
    /// Creates an agent with the tools of `toolsets`, answering in plain text.
    ///
    /// On failure the toolsets are closed.
    pub async fn new(model: ChatModel<P>, mut toolsets: Vec<Box<dyn ToolSet<C>>>) -> Result<Self> {
        match collect_tools(&toolsets).await {
            Ok((tools, routes)) => Ok(Self {
                model,
                system_prompt: None,
                toolsets,
                tools,
                routes,
                middlewares: Vec::new(),
                max_iterations: DEFAULT_MAX_ITERATIONS,
                response_format: None,
                logprobs: false,
                output: PhantomData,
            }),
            Err(e) => {
                close_all(&mut toolsets).await;
                Err(e)
            }
        }
    }
}

impl<P: LlmProvider, C: Sync, O: Output> Agent<P, C, O> {
    /// Makes the agent answer with `T`, such as [`Json`](crate::Json) of a type.
    pub fn with_output<T: Output>(self) -> Agent<P, C, T> {
        Agent {
            model: self.model,
            system_prompt: self.system_prompt,
            toolsets: self.toolsets,
            tools: self.tools,
            routes: self.routes,
            middlewares: self.middlewares,
            max_iterations: self.max_iterations,
            response_format: T::response_format(),
            logprobs: self.logprobs,
            output: PhantomData,
        }
    }

    /// Sends `prompt` as a system message ahead of the conversation.
    ///
    /// It is part of every model call, but never of the `messages` passed to
    /// [`invoke`](Self::invoke), nor seen by [`Middleware::before_agent`]. A
    /// system message already in there is sent after it.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = Some(Message::system(prompt));
        self
    }

    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Asks the model for the logprobs of the generated tokens, reported in
    /// [`Event::Delta`] and [`Event::Reply`].
    pub fn logprobs(mut self, logprobs: bool) -> Self {
        self.logprobs = logprobs;
        self
    }

    /// Adds a middleware, inside the ones added before.
    pub fn with_middleware(mut self, middleware: impl Middleware<C> + 'static) -> Self {
        self.middlewares.push(Box::new(middleware));
        self
    }

    /// The tools of the toolsets, as offered to the model.
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }

    /// Closes the toolsets, in reverse order.
    pub async fn close(mut self) {
        close_all(&mut self.toolsets).await;
    }

    /// Runs the model until it answers without calling tools.
    ///
    /// Appends the assistant and tool messages of this run to `messages` and
    /// returns them with the parsed final reply. On error, or when the
    /// returned future is dropped before it finishes, `messages` is left as
    /// it was, except for changes by [`Middleware::before_agent`].
    pub async fn invoke<'m>(
        &self,
        messages: &'m mut Vec<Message>,
        ctx: &C,
    ) -> Result<Response<'m, O>> {
        self.run_guarded(messages, ctx, None).await
    }

    /// Like [`Agent::invoke`], streaming the replies and reporting the
    /// progress to `on_event`.
    pub async fn invoke_streaming<'m>(
        &self,
        messages: &'m mut Vec<Message>,
        ctx: &C,
        mut on_event: impl FnMut(Event<'_>) + Send,
    ) -> Result<Response<'m, O>> {
        self.run_guarded(messages, ctx, Some(&mut on_event)).await
    }

    async fn run_guarded<'m>(
        &self,
        messages: &'m mut Vec<Message>,
        ctx: &C,
        on_event: Option<OnEvent<'_>>,
    ) -> Result<Response<'m, O>> {
        for middleware in &self.middlewares {
            let result = middleware.before_agent(messages, ctx).await;
            result.map_err(Error::Middleware)?;
        }

        let mut guard = RunMessages::new(messages, self.system_prompt.clone());
        let events = Events(on_event.map(Mutex::new));
        let (output, usage) = self.run(guard.all(), ctx, &events).await?;

        for middleware in self.middlewares.iter().rev() {
            let result = middleware.after_agent(guard.added(), ctx).await;
            result.map_err(Error::Middleware)?;
        }

        Ok(Response {
            messages: guard.commit(),
            output,
            usage,
        })
    }

    async fn run(
        &self,
        messages: &mut Vec<Message>,
        ctx: &C,
        events: &Events<'_>,
    ) -> Result<(O, Option<Usage>)> {
        let mut usage: Option<Usage> = None;
        for _ in 0..self.max_iterations {
            let request = ModelRequest {
                messages,
                tools: &self.tools,
                response_format: self.response_format.as_ref(),
                settings: self.model.settings(),
                logprobs: self.logprobs,
            };
            let call = ModelCall {
                model: &self.model,
                request,
                events,
                changed: Mutex::default(),
            };
            let next = ModelNext::new(&self.middlewares, &call);
            let mut completion = next.run(request, ctx).await?;
            if let Some(reply_usage) = completion.usage.take() {
                *usage.get_or_insert_default() += reply_usage;
            }
            let choice = first_choice(completion)?;
            let changed = call.changed.into_inner();
            let mut changed = changed.unwrap_or_else(PoisonError::into_inner);

            events.emit(Event::Reply(&choice));
            let reply = choice.message;
            if let Some(messages) = &mut changed.messages {
                messages.push(reply.clone());
            }
            messages.push(reply);

            let reply = &messages[messages.len() - 1];
            let calls = reply.tool_calls.as_deref().unwrap_or_default();
            if calls.is_empty() {
                let content = reply.content.as_deref().unwrap_or_default();
                let output = O::parse(content).map_err(|source| Error::InvalidOutput {
                    content: content.to_owned(),
                    source,
                })?;
                return Ok((output, usage));
            }

            // The calls were made against the request as changed by the middlewares
            let conversation = changed.messages.as_deref().unwrap_or(messages);
            let tools = changed.tools.as_deref().unwrap_or(&self.tools);
            let mut pending: FuturesUnordered<_> = calls
                .iter()
                .enumerate()
                .map(|(index, call)| async move {
                    let request = ToolCallRequest {
                        call,
                        tool: tools.iter().find(|t| t.function.name == call.function.name),
                        messages: conversation,
                    };
                    let next = ToolNext::new(&self.middlewares, self);
                    let result = next.run(request, ctx).await?;
                    Ok::<_, Error>((index, Message::tool(&call.id, result.into_message())))
                })
                .collect();

            // Reported as soon as each tool finishes, but added afterwards:
            // the running calls borrow the conversation. Kept in the order of the
            // calls, as some chat templates leave out the call ID, so the model
            // can only match the results by their position
            let mut results = BTreeMap::new();
            while let Some(result) = pending.next().await {
                let (index, message) = result?;
                events.emit(Event::ToolResult(&message));
                results.insert(index, message);
            }
            drop(pending);
            messages.extend(results.into_values());
        }

        Err(Error::MaxIterations(self.max_iterations))
    }
}

#[async_trait]
impl<P: LlmProvider, C: Sync, O: Output> ToolEndpoint<C> for Agent<P, C, O> {
    /// Errors are reported back to the model so it can correct itself.
    async fn call_tool(&self, request: ToolCallRequest<'_>, ctx: &C) -> ToolResult {
        let function = &request.call.function;
        let name = &function.name;
        // A tool the model was not offered is as unknown as one that does not exist
        let route = request.tool.and_then(|_| self.routes.get(name));
        let Some(&toolset) = route else {
            return ToolResult::Failed(format!("unknown tool {name:?}"));
        };

        let arguments = match function.arguments.as_str() {
            "" => "{}",
            arguments => arguments,
        };
        let args = match serde_json::from_str(arguments) {
            Ok(Value::Object(args)) => args,
            Ok(_) => return ToolResult::Failed("arguments must be a JSON object".to_owned()),
            Err(e) => return ToolResult::Failed(format!("arguments are not valid JSON: {e}")),
        };

        self.toolsets[toolset].call(name, args, ctx).await
    }
}

type OnEvent<'e> = &'e mut (dyn FnMut(Event<'_>) + Send);

/// The event callback of a run, if streaming.
///
/// Locked because middlewares share the model call, and may run it repeatedly.
struct Events<'e>(Option<Mutex<OnEvent<'e>>>);

impl Events<'_> {
    fn is_streaming(&self) -> bool {
        self.0.is_some()
    }

    fn emit(&self, event: Event<'_>) {
        if let Some(on_event) = &self.0 {
            let mut on_event = on_event.lock().unwrap_or_else(PoisonError::into_inner);
            (*on_event)(event);
        }
    }
}

/// What the middlewares changed in the request that reached the model.
#[derive(Default)]
struct Changed {
    messages: Option<Vec<Message>>,
    tools: Option<Vec<Tool>>,
}

/// One model call of a run.
struct ModelCall<'a, 'e, P: LlmProvider> {
    model: &'a ChatModel<P>,
    /// The request as made by the agent.
    request: ModelRequest<'a>,
    events: &'a Events<'e>,
    changed: Mutex<Changed>,
}

#[async_trait]
impl<P: LlmProvider> ModelEndpoint for ModelCall<'_, '_, P> {
    async fn call_model(&self, request: ModelRequest<'_>) -> Result<ChatCompletion> {
        // Only copy what is no longer the agent's own
        let same_messages = std::ptr::eq(request.messages, self.request.messages);
        let same_tools = std::ptr::eq(request.tools, self.request.tools);
        *self.changed.lock().unwrap_or_else(PoisonError::into_inner) = Changed {
            messages: (!same_messages).then(|| request.messages.to_vec()),
            tools: (!same_tools).then(|| request.tools.to_vec()),
        };

        let options = CompletionOptions {
            settings: Some(request.settings),
            tools: request.tools,
            response_format: request.response_format,
            logprobs: request.logprobs,
            ..Default::default()
        };
        if self.events.is_streaming() {
            self.stream(request.messages, options).await
        } else {
            Ok(self.model.completion(request.messages, options).await?)
        }
    }
}

impl<P: LlmProvider> ModelCall<'_, '_, P> {
    /// Streams a completion, reporting the deltas of its first choice.
    async fn stream(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
    ) -> Result<ChatCompletion> {
        let mut chunks = self.model.stream(messages, options).await?;
        let mut completion: Option<ChatCompletion> = None;
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk?;
            let completion = match &mut completion {
                Some(completion) => {
                    completion.append_chunk(&chunk);
                    completion
                }
                None => completion.insert(ChatCompletion::from_chunk(&chunk)),
            };

            // The agent only uses the first choice
            let delta = chunk.choices.iter().find(|c| c.index == 0);
            let partial = completion.choices.iter().find(|c| c.index == 0);
            if let (Some(delta), Some(partial)) = (delta, partial) {
                self.events.emit(Event::Delta {
                    delta: &delta.delta,
                    partial,
                });
            }
        }

        completion.ok_or(Error::EmptyStream)
    }
}

async fn collect_tools<C: Sync>(
    toolsets: &[Box<dyn ToolSet<C>>],
) -> Result<(Vec<Tool>, HashMap<String, usize>)> {
    let mut tools = Vec::new();
    let mut routes = HashMap::new();
    for (i, toolset) in toolsets.iter().enumerate() {
        for tool in toolset.list_tools().await.map_err(Error::ToolSet)? {
            let name = &tool.function.name;
            if routes.insert(name.clone(), i).is_some() {
                return Err(Error::DuplicateTool(name.clone()));
            }
            tools.push(tool);
        }
    }
    Ok((tools, routes))
}

async fn close_all<C: Sync>(toolsets: &mut [Box<dyn ToolSet<C>>]) {
    for toolset in toolsets.iter_mut().rev() {
        toolset.close().await;
    }
}

fn first_choice(completion: ChatCompletion) -> Result<Choice> {
    let choice = completion.choices.into_iter().next();
    choice.ok_or(Error::NoChoices)
}

/// The messages during a run, headed by the system prompt.
///
/// Unless committed, dropping it restores the messages from before the run.
struct RunMessages<'m> {
    messages: Option<&'m mut Vec<Message>>,
    has_prompt: bool,
    /// Where the messages added by the run start.
    start: usize,
}

impl<'m> RunMessages<'m> {
    fn new(messages: &'m mut Vec<Message>, system_prompt: Option<Message>) -> Self {
        let has_prompt = system_prompt.is_some();
        messages.splice(..0, system_prompt);
        Self {
            start: messages.len(),
            messages: Some(messages),
            has_prompt,
        }
    }

    fn all(&mut self) -> &mut Vec<Message> {
        self.messages.as_deref_mut().expect("not committed")
    }

    fn added(&mut self) -> &[Message] {
        let start = self.start;
        &self.all()[start..]
    }

    /// Keeps the messages added by the run, and returns them.
    fn commit(mut self) -> &'m [Message] {
        let messages = self.messages.take().expect("not committed");
        if self.has_prompt {
            messages.remove(0);
        }
        &messages[self.start - usize::from(self.has_prompt)..]
    }
}

impl Drop for RunMessages<'_> {
    fn drop(&mut self) {
        if let Some(messages) = self.messages.take() {
            messages.truncate(self.start);
            if self.has_prompt {
                messages.remove(0);
            }
        }
    }
}
