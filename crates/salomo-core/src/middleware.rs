//! Hooks into the runs of an agent.

use std::borrow::Cow;

use async_trait::async_trait;
use salomo_llm::{ChatCompletion, Message, ModelSettings, ResponseFormat, Tool, ToolCall};

use crate::agent::Result;
use crate::run::RunContext;
use crate::tools::{BoxError, ToolResult};

/// A model call about to be made.
#[derive(Debug, Clone, Copy)]
pub struct ModelRequest<'a> {
    /// The full conversation sent to the model.
    pub messages: &'a [Message],
    pub tools: &'a [Tool],
    pub response_format: Option<&'a ResponseFormat>,
    /// How to generate the reply: the settings of the agent's model, unless
    /// changed by a middleware.
    pub settings: &'a ModelSettings,
    /// Ask the model for the logprobs of the generated tokens.
    pub logprobs: bool,
}

/// A tool call about to be made.
#[derive(Debug, Clone, Copy)]
pub struct ToolCallRequest<'a> {
    pub call: &'a ToolCall,
    /// The definition the call was made against; `None` if the model was not
    /// offered the tool, in which case the agent refuses to run it.
    pub tool: Option<&'a Tool>,
    /// The conversation leading up to the call, ending with the reply that
    /// made it.
    pub messages: &'a [Message],
}

/// Hooks into the runs of an [`Agent`](crate::Agent); implement only the
/// methods you need.
///
/// Middlewares apply in the order they were added: the first one's
/// `before_agent` runs first, its `wrap_*` are the outermost, and its
/// `after_agent` runs last. An error from any hook ends the run.
///
/// One middleware serves all runs, also at the same time: keep what belongs to a
/// run in [`RunContext::state`], and what the next runs of the conversation need
/// in [`RunContext::conversation_state`].
///
/// To change a request, pass on a new one borrowing the changed data:
///
/// ```ignore
/// let mut messages = request.messages.to_vec();
/// messages.insert(0, Message::system("Be brief."));
/// next.run(ModelRequest { messages: &messages, ..request }, ctx).await
/// ```
#[async_trait]
#[allow(unused_variables)]
pub trait Middleware<C: Sync = ()>: Send + Sync {
    /// Called once at the start of a run with the input messages.
    ///
    /// Change `messages` with [`Cow::to_mut`], which copies them the first time.
    /// The changes stay in the conversation, but are undone when the run fails.
    /// [`RunContext::conversation_state`] is not, so do not rely on it to know
    /// what was changed.
    async fn before_agent(
        &self,
        messages: &mut Cow<'_, [Message]>,
        ctx: &RunContext<'_, C>,
    ) -> Result<(), BoxError> {
        Ok(())
    }

    /// Called once when a run succeeds, with the messages it produced; the
    /// last one is the final reply.
    async fn after_agent(
        &self,
        messages: &[Message],
        ctx: &RunContext<'_, C>,
    ) -> Result<(), BoxError> {
        Ok(())
    }

    /// Wraps a model call; `next` continues it, and may be run any number of
    /// times.
    async fn wrap_model(
        &self,
        request: ModelRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ModelNext<'_, C>,
    ) -> Result<ChatCompletion> {
        next.run(request, ctx).await
    }

    /// Wraps a tool call; `next` continues it, and may be run any number of
    /// times. Returns the result sent to the model.
    ///
    /// Failures of the tool itself are results too ([`ToolResult::Failed`]).
    /// To block a call, return [`ToolResult::Refused`] without running `next`.
    async fn wrap_tool_call(
        &self,
        request: ToolCallRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ToolNext<'_, C>,
    ) -> Result<ToolResult> {
        next.run(request, ctx).await
    }
}

/// The actual model call, after all middlewares.
#[async_trait]
pub(crate) trait ModelEndpoint: Sync {
    async fn call_model(&self, request: ModelRequest<'_>) -> Result<ChatCompletion>;
}

/// The actual tool call, after all middlewares.
#[async_trait]
pub(crate) trait ToolEndpoint<C: Sync>: Sync {
    async fn call_tool(&self, request: ToolCallRequest<'_>, ctx: &C) -> ToolResult;
}

/// The rest of a model call: the following middlewares, then the model.
pub struct ModelNext<'a, C: Sync> {
    middlewares: &'a [Box<dyn Middleware<C>>],
    endpoint: &'a dyn ModelEndpoint,
}

impl<'a, C: Sync> ModelNext<'a, C> {
    pub(crate) fn new(
        middlewares: &'a [Box<dyn Middleware<C>>],
        endpoint: &'a dyn ModelEndpoint,
    ) -> Self {
        Self {
            middlewares,
            endpoint,
        }
    }

    pub async fn run(
        self,
        request: ModelRequest<'_>,
        ctx: &RunContext<'_, C>,
    ) -> Result<ChatCompletion> {
        match self.middlewares.split_first() {
            Some((first, rest)) => {
                let next = Self::new(rest, self.endpoint);
                first.wrap_model(request, ctx, next).await
            }
            None => self.endpoint.call_model(request).await,
        }
    }
}

// Not derived: that would require `C: Copy`
impl<C: Sync> Clone for ModelNext<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: Sync> Copy for ModelNext<'_, C> {}

/// The rest of a tool call: the following middlewares, then the tool.
pub struct ToolNext<'a, C: Sync> {
    middlewares: &'a [Box<dyn Middleware<C>>],
    endpoint: &'a dyn ToolEndpoint<C>,
}

impl<'a, C: Sync> ToolNext<'a, C> {
    pub(crate) fn new(
        middlewares: &'a [Box<dyn Middleware<C>>],
        endpoint: &'a dyn ToolEndpoint<C>,
    ) -> Self {
        Self {
            middlewares,
            endpoint,
        }
    }

    pub async fn run(
        self,
        request: ToolCallRequest<'_>,
        ctx: &RunContext<'_, C>,
    ) -> Result<ToolResult> {
        match self.middlewares.split_first() {
            Some((first, rest)) => {
                let next = Self::new(rest, self.endpoint);
                first.wrap_tool_call(request, ctx, next).await
            }
            None => Ok(self.endpoint.call_tool(request, ctx.context).await),
        }
    }
}

impl<C: Sync> Clone for ToolNext<'_, C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: Sync> Copy for ToolNext<'_, C> {}
