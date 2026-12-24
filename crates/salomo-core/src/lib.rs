// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Agent and tools for salomo.

pub mod agent;
pub mod middleware;
pub mod output;
pub mod run;
mod schema;
pub mod tools;

pub use agent::{Agent, AgentBuilder, Error, Event, Response, Result};
pub use middleware::{Middleware, ModelNext, ModelRequest, ToolCallRequest, ToolNext};
pub use output::{Json, Output};
pub use run::{Conversation, RunContext, State};
#[cfg(feature = "mcp")]
pub use tools::McpToolSet;
pub use tools::{BoxError, FunctionTool, Tool, ToolResult, ToolSet, Tools, toolify};
