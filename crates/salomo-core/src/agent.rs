//! Agent running the model and its tool calls.

use std::collections::HashMap;

use futures::future::join_all;
use salomo_llm::{ChatModel, LlmProvider, Message, ToolCall};
use serde_json::Value;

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
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

const DEFAULT_MAX_ITERATIONS: usize = 20;

pub struct Agent<P: LlmProvider, C: Sync = ()> {
    model: ChatModel<P>,
    toolsets: Vec<Box<dyn ToolSet<C>>>,
    tools: Vec<salomo_llm::Tool>,
    routes: HashMap<String, usize>,
    max_iterations: usize,
}

impl<P: LlmProvider, C: Sync> Agent<P, C> {
    /// Creates an agent with the tools of `toolsets`.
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
            }),
            Err(e) => {
                close_all(&mut toolsets).await;
                Err(e)
            }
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
    /// returns them. On error `messages` is left as it was.
    pub async fn invoke<'m>(
        &self,
        messages: &'m mut Vec<Message>,
        ctx: &C,
    ) -> Result<&'m [Message]> {
        let start = messages.len();
        match self.run(messages, ctx).await {
            Ok(()) => Ok(&messages[start..]),
            Err(e) => {
                messages.truncate(start);
                Err(e)
            }
        }
    }

    async fn run(&self, messages: &mut Vec<Message>, ctx: &C) -> Result<()> {
        for _ in 0..self.max_iterations {
            let response = self
                .model
                .completion(messages, &self.tools, None, None)
                .await?;
            let reply = response
                .choices
                .into_iter()
                .next()
                .ok_or(Error::NoChoices)?
                .message;
            let calls = reply.tool_calls.clone().unwrap_or_default();
            messages.push(reply);

            if calls.is_empty() {
                return Ok(());
            }

            let results = join_all(calls.iter().map(|call| self.call_tool(call, ctx))).await;
            for (call, result) in calls.iter().zip(results) {
                messages.push(Message::tool(&call.id, result));
            }
        }

        Err(Error::MaxIterations(self.max_iterations))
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
