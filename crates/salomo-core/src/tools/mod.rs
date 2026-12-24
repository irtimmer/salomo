//! Tools the agent can call.

pub mod function;
#[cfg(feature = "mcp")]
pub mod mcp;

use std::collections::HashMap;
use std::fmt::Display;
use std::future::Future;

use async_trait::async_trait;
use futures::future::BoxFuture;
use salomo_llm as llm;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

pub use function::{FunctionTool, toolify};
#[cfg(feature = "mcp")]
pub use mcp::McpToolSet;

use crate::schema;

/// Error returned by a tool or toolset.
pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// The outcome of a tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolResult {
    /// What the tool returned.
    Success(String),
    /// Why the call failed.
    Failed(String),
    /// Why the call was not allowed; the tool did not run.
    Refused(String),
}

impl ToolResult {
    /// The text sent to the model.
    pub fn into_message(self) -> String {
        match self {
            Self::Success(text) | Self::Refused(text) => text,
            Self::Failed(error) => format!("Error: {error}"),
        }
    }

    /// Changes the text, keeping the kind of outcome.
    pub fn map(self, f: impl FnOnce(String) -> String) -> Self {
        match self {
            Self::Success(text) => Self::Success(f(text)),
            Self::Failed(error) => Self::Failed(f(error)),
            Self::Refused(reason) => Self::Refused(f(reason)),
        }
    }
}

impl<E: Display> From<Result<String, E>> for ToolResult {
    fn from(result: Result<String, E>) -> Self {
        match result {
            Ok(text) => Self::Success(text),
            Err(error) => Self::Failed(error.to_string()),
        }
    }
}

/// A tool with typed arguments.
///
/// The doc comment of [`Tool::Args`] becomes the description of the tool and
/// the doc comments of its fields describe the parameters.
pub trait Tool<C = ()>: Send + Sync {
    type Args: DeserializeOwned + JsonSchema + Send;
    type Output: Serialize;

    fn name(&self) -> &str;

    fn call(
        &self,
        args: Self::Args,
        ctx: &C,
    ) -> impl Future<Output = Result<Self::Output, BoxError>> + Send;
}

/// A set of tools, called by name.
///
/// A toolset is ready for use once constructed; [`ToolSet::close`] releases
/// what it holds.
#[async_trait]
pub trait ToolSet<C: Sync = ()>: Send + Sync {
    async fn list_tools(&self) -> Result<Vec<llm::Tool>, BoxError>;

    async fn call(&self, name: &str, args: Map<String, Value>, ctx: &C) -> ToolResult;

    async fn close(&mut self) {}
}

/// Type-erased [`Tool`], so tools of different types can be stored together.
trait DynTool<C>: Send + Sync {
    fn call<'a>(
        &'a self,
        args: Map<String, Value>,
        ctx: &'a C,
    ) -> BoxFuture<'a, Result<String, BoxError>>;
}

impl<C: Sync, T: Tool<C>> DynTool<C> for T {
    fn call<'a>(
        &'a self,
        args: Map<String, Value>,
        ctx: &'a C,
    ) -> BoxFuture<'a, Result<String, BoxError>> {
        Box::pin(async move {
            let args = serde_json::from_value(Value::Object(args))?;
            match serde_json::to_value(Tool::call(self, args, ctx).await?)? {
                Value::String(s) => Ok(s),
                value => Ok(value.to_string()),
            }
        })
    }
}

fn describe<C, T: Tool<C>>(tool: &T) -> llm::Tool {
    let schema = schema::schema_for::<T::Args>(true);
    let description = schema::description(&schema);

    let mut parameters = Map::new();
    parameters.insert("type".into(), json!("object"));
    parameters.insert(
        "properties".into(),
        schema
            .get("properties")
            .cloned()
            .unwrap_or_else(|| json!({})),
    );
    if let Some(required) = schema.get("required") {
        parameters.insert("required".into(), required.clone());
    }

    llm::Tool {
        r#type: llm::FunctionType::Function,
        function: llm::FunctionDefinition {
            name: tool.name().to_owned(),
            description,
            parameters: Some(parameters),
            strict: None,
        },
    }
}

/// A toolset of local [`Tool`]s.
pub struct Tools<C = ()> {
    descriptions: Vec<llm::Tool>,
    tools: Vec<Box<dyn DynTool<C>>>,
    index: HashMap<String, usize>,
}

impl<C: Sync> Tools<C> {
    pub fn new() -> Self {
        Self {
            descriptions: Vec::new(),
            tools: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn with<T: Tool<C> + 'static>(mut self, tool: T) -> Self {
        self.descriptions.push(describe(&tool));
        self.index.insert(tool.name().to_owned(), self.tools.len());
        self.tools.push(Box::new(tool));
        self
    }
}

impl<C: Sync> Default for Tools<C> {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl<C: Sync> ToolSet<C> for Tools<C> {
    async fn list_tools(&self) -> Result<Vec<llm::Tool>, BoxError> {
        Ok(self.descriptions.clone())
    }

    async fn call(&self, name: &str, args: Map<String, Value>, ctx: &C) -> ToolResult {
        match self.index.get(name) {
            Some(&i) => self.tools[i].call(args, ctx).await.into(),
            None => ToolResult::Failed(format!("unknown tool {name:?}")),
        }
    }
}
