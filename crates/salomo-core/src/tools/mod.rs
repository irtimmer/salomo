// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

pub mod function;
#[cfg(feature = "mcp")]
pub mod mcp;

use std::fmt::Display;
use std::future::Future;

use async_trait::async_trait;
use salomo_llm as llm;
use schemars::JsonSchema;
use schemars::generate::Contract;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

pub use function::{FunctionTool, toolify};
#[cfg(feature = "mcp")]
pub use mcp::McpToolSet;

use crate::schema;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolResult {
    Success(String),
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
    type Output: Serialize + JsonSchema;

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
#[async_trait]
trait DynTool<C: Sync>: Send + Sync {
    async fn call(&self, args: Map<String, Value>, ctx: &C) -> Result<String, BoxError>;
}

#[async_trait]
impl<C: Sync, T: Tool<C>> DynTool<C> for T {
    async fn call(&self, args: Map<String, Value>, ctx: &C) -> Result<String, BoxError> {
        let args = serde_json::from_value(Value::Object(args))?;
        match serde_json::to_value(Tool::call(self, args, ctx).await?)? {
            Value::String(s) => Ok(s),
            value => Ok(value.to_string()),
        }
    }
}

fn describe<C, T: Tool<C>>(tool: &T) -> llm::Tool {
    let mut schema = schema::schema_for::<T::Args>(true, Contract::Deserialize);
    let description = schema::description(&schema);
    schema.retain(|key, _| matches!(key.as_str(), "properties" | "required"));
    schema.insert("type".into(), "object".into());
    schema.entry("properties").or_insert_with(|| json!({}));
    let output_schema = schema::schema_for::<T::Output>(false, Contract::Serialize);
    llm::Tool {
        output_schema: Some(output_schema),
        ..llm::Tool::new(tool.name(), description, schema)
    }
}

pub struct Tools<C = ()>(Vec<(llm::Tool, Box<dyn DynTool<C>>)>);

impl<C: Sync> Tools<C> {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    pub fn with<T: Tool<C> + 'static>(mut self, tool: T) -> Self {
        self.0.push((describe(&tool), Box::new(tool)));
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
        Ok(self.0.iter().map(|(tool, _)| tool.clone()).collect())
    }

    async fn call(&self, name: &str, args: Map<String, Value>, ctx: &C) -> ToolResult {
        match self.0.iter().find(|(tool, _)| tool.function.name == name) {
            Some((_, tool)) => tool.call(args, ctx).await.into(),
            None => ToolResult::Failed(format!("unknown tool {name:?}")),
        }
    }
}
