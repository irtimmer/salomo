//! Agent and tools for salomo.

pub mod agent;
pub mod tools;

pub use agent::{Agent, Error, Event, Result};
pub use tools::{BoxError, FunctionTool, Tool, ToolSet, Tools, toolify};
