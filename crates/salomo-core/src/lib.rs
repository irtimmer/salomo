//! Agent and tools for salomo.

pub mod agent;
pub mod middleware;
pub mod output;
mod schema;
pub mod tools;

pub use agent::{Agent, Error, Event, Response, Result};
pub use middleware::{Middleware, ModelNext, ModelRequest, ToolCallRequest, ToolNext};
pub use output::{Json, Output};
pub use tools::{BoxError, FunctionTool, Tool, ToolSet, Tools, toolify};
