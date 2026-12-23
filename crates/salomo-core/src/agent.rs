//! Agent running the model and its tool calls.

use std::collections::HashMap;
use std::marker::PhantomData;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use salomo_llm::{
    ChatCompletion, ChatModel, CompletionOptions, Delta, LlmProvider, Message, ResponseFormat,
    ToolCall,
};
use serde_json::Value;

use crate::output::Output;
use crate::tools::{BoxError, ToolSet};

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
}

/// Progress of [`Agent::invoke_streaming`].
#[derive(Debug, Clone, Copy)]
pub enum Event<'a> {
    /// A piece of the assistant message being streamed, and that message so far.
    Delta {
        delta: &'a Delta,
        partial: &'a Message,
    },
    /// A complete message: an assistant reply or a tool result.
    Message(&'a Message),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

const DEFAULT_MAX_ITERATIONS: usize = 20;

/// An agent answering with `O`: plain text by default, see [`Agent::with_output`].
pub struct Agent<P: LlmProvider, C: Sync = (), O = String> {
    model: ChatModel<P>,
    toolsets: Vec<Box<dyn ToolSet<C>>>,
    tools: Vec<salomo_llm::Tool>,
    routes: HashMap<String, usize>,
    max_iterations: usize,
    response_format: Option<ResponseFormat>,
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
                toolsets,
                tools,
                routes,
                max_iterations: DEFAULT_MAX_ITERATIONS,
                response_format: None,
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
            toolsets: self.toolsets,
            tools: self.tools,
            routes: self.routes,
            max_iterations: self.max_iterations,
            response_format: T::response_format(),
            output: PhantomData,
        }
    }

    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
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
    /// it was.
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
        on_event: Option<&mut (dyn FnMut(Event<'_>) + Send)>,
    ) -> Result<Response<'m, O>> {
        let start = messages.len();
        let mut guard = Rollback {
            messages: Some(messages),
            len: start,
        };
        let output = self.run(guard.messages(), ctx, on_event).await?;
        Ok(Response {
            messages: &guard.commit()[start..],
            output,
        })
    }

    async fn run(
        &self,
        messages: &mut Vec<Message>,
        ctx: &C,
        mut on_event: Option<&mut (dyn FnMut(Event<'_>) + Send)>,
    ) -> Result<O> {
        let options = CompletionOptions {
            tools: &self.tools,
            response_format: self.response_format.as_ref(),
            ..Default::default()
        };

        for _ in 0..self.max_iterations {
            let reply = match on_event.as_deref_mut() {
                None => first_message(self.model.completion(messages, options).await?)?,
                Some(on_event) => self.stream_reply(messages, options, on_event).await?,
            };
            let calls = reply.tool_calls.clone().unwrap_or_default();
            messages.push(reply);
            if let Some(on_event) = on_event.as_deref_mut() {
                on_event(Event::Message(&messages[messages.len() - 1]));
            }

            if calls.is_empty() {
                let content = messages[messages.len() - 1].content.as_deref();
                let content = content.unwrap_or_default();
                return O::parse(content).map_err(|source| Error::InvalidOutput {
                    content: content.to_owned(),
                    source,
                });
            }

            // Results are added as soon as each tool finishes
            let mut pending: FuturesUnordered<_> = calls
                .iter()
                .map(|call| async move { (call, self.call_tool(call, ctx).await) })
                .collect();
            while let Some((call, result)) = pending.next().await {
                messages.push(Message::tool(&call.id, result));
                if let Some(on_event) = on_event.as_deref_mut() {
                    on_event(Event::Message(&messages[messages.len() - 1]));
                }
            }
        }

        Err(Error::MaxIterations(self.max_iterations))
    }

    /// Streams a reply, reporting the deltas of its first choice.
    async fn stream_reply(
        &self,
        messages: &[Message],
        options: CompletionOptions<'_>,
        on_event: &mut (dyn FnMut(Event<'_>) + Send),
    ) -> Result<Message> {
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
                on_event(Event::Delta {
                    delta: &delta.delta,
                    partial: &partial.message,
                });
            }
        }

        first_message(completion.ok_or(Error::EmptyStream)?)
    }

    /// Errors are reported back to the model so it can correct itself.
    async fn call_tool(&self, call: &ToolCall, ctx: &C) -> String {
        let name = &call.function.name;
        let Some(&toolset) = self.routes.get(name) else {
            return format!("Error: unknown tool {name:?}");
        };

        let arguments = match call.function.arguments.as_str() {
            "" => "{}",
            arguments => arguments,
        };
        let args = match serde_json::from_str(arguments) {
            Ok(Value::Object(args)) => args,
            Ok(_) => return "Error: arguments must be a JSON object".to_owned(),
            Err(e) => return format!("Error: arguments are not valid JSON: {e}"),
        };

        match self.toolsets[toolset].call(name, args, ctx).await {
            Ok(result) => result,
            Err(e) => format!("Error: {e}"),
        }
    }
}

async fn collect_tools<C: Sync>(
    toolsets: &[Box<dyn ToolSet<C>>],
) -> Result<(Vec<salomo_llm::Tool>, HashMap<String, usize>)> {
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

fn first_message(completion: ChatCompletion) -> Result<Message> {
    let choice = completion.choices.into_iter().next();
    Ok(choice.ok_or(Error::NoChoices)?.message)
}

/// Truncates the messages back to `len` when dropped, unless committed.
struct Rollback<'m> {
    messages: Option<&'m mut Vec<Message>>,
    len: usize,
}

impl<'m> Rollback<'m> {
    fn messages(&mut self) -> &mut Vec<Message> {
        self.messages.as_deref_mut().expect("not committed")
    }

    fn commit(mut self) -> &'m mut Vec<Message> {
        self.messages.take().expect("not committed")
    }
}

impl Drop for Rollback<'_> {
    fn drop(&mut self) {
        if let Some(messages) = self.messages.take() {
            messages.truncate(self.len);
        }
    }
}
