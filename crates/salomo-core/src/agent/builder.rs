//! Building an agent.

use std::collections::HashMap;
use std::marker::PhantomData;

use salomo_llm::{ChatModel, LlmProvider, Message};

use super::{Agent, Result, close_all, collect_tools};
use crate::middleware::Middleware;
use crate::output::Output;
use crate::tools::{Tool, ToolSet, Tools};

const DEFAULT_MAX_ITERATIONS: usize = 20;

/// Builds an [`Agent`], see [`Agent::builder`].
pub struct AgentBuilder<P: LlmProvider, C: Sync = (), O = String> {
    /// Without its tools, as listing them can fail.
    agent: Agent<P, C, O>,
    tools: Tools<C>,
}

impl<P: LlmProvider, C: Sync> AgentBuilder<P, C> {
    pub(super) fn new(model: ChatModel<P>) -> Self {
        Self {
            agent: Agent {
                model,
                system_prompt: None,
                toolsets: Vec::new(),
                tools: Vec::new(),
                routes: HashMap::new(),
                middlewares: Vec::new(),
                max_iterations: DEFAULT_MAX_ITERATIONS,
                response_format: None,
                logprobs: false,
                output: PhantomData,
            },
            tools: Tools::new(),
        }
    }
}

impl<P: LlmProvider, C: Sync + 'static, O: Output> AgentBuilder<P, C, O> {
    /// Adds a local tool.
    pub fn tool(mut self, tool: impl Tool<C> + 'static) -> Self {
        self.tools = self.tools.with(tool);
        self
    }

    /// Adds the tools of a toolset, such as an MCP server.
    pub fn toolset(self, toolset: impl ToolSet<C> + 'static) -> Self {
        self.toolsets([Box::new(toolset) as Box<dyn ToolSet<C>>])
    }

    /// Adds the tools of several toolsets.
    pub fn toolsets(mut self, toolsets: impl IntoIterator<Item = Box<dyn ToolSet<C>>>) -> Self {
        self.agent.toolsets.extend(toolsets);
        self
    }

    /// Adds a middleware, inside the ones added before.
    pub fn middleware(mut self, middleware: impl Middleware<C> + 'static) -> Self {
        self.agent.middlewares.push(Box::new(middleware));
        self
    }

    /// Sends `prompt` as a system message ahead of the conversation.
    ///
    /// It is part of every model call, but never of the conversation passed
    /// to [`Agent::invoke`], nor seen by [`Middleware::before_agent`]. A system
    /// message already in there is sent after it.
    pub fn system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.agent.system_prompt = Some(Message::system(prompt.into()));
        self
    }

    /// The number of model calls after which a run fails, 20 by default.
    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.agent.max_iterations = max_iterations;
        self
    }

    /// Asks the model for the logprobs of the generated tokens, reported in
    /// [`Event::Delta`](super::Event::Delta) and
    /// [`Event::Reply`](super::Event::Reply).
    pub fn logprobs(mut self, logprobs: bool) -> Self {
        self.agent.logprobs = logprobs;
        self
    }

    /// Makes the agent answer with `T`, such as [`Json`](crate::Json) of a
    /// type, instead of plain text.
    pub fn output<T: Output>(self) -> AgentBuilder<P, C, T> {
        let agent = self.agent;
        AgentBuilder {
            agent: Agent {
                model: agent.model,
                system_prompt: agent.system_prompt,
                toolsets: agent.toolsets,
                tools: agent.tools,
                routes: agent.routes,
                middlewares: agent.middlewares,
                max_iterations: agent.max_iterations,
                response_format: T::response_format(),
                logprobs: agent.logprobs,
                output: PhantomData,
            },
            tools: self.tools,
        }
    }

    /// Lists the tools of the toolsets and creates the agent.
    ///
    /// On failure the toolsets are closed.
    pub async fn build(self) -> Result<Agent<P, C, O>> {
        let mut agent = self.agent;
        agent.toolsets.insert(0, Box::new(self.tools));
        match collect_tools(&agent.toolsets).await {
            Ok((tools, routes)) => Ok(Agent {
                tools,
                routes,
                ..agent
            }),
            Err(e) => {
                close_all(&mut agent.toolsets).await;
                Err(e)
            }
        }
    }
}
