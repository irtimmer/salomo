//! Terminal front end for salomo agents: an interactive chat, live rendering
//! of streamed replies, choosing a model as `<provider>/<model>`, and MCP
//! servers from an `mcp.json` file.

pub mod chat;
pub mod mcp;
pub mod model;
pub mod render;

pub use chat::{ask, chat, print_error};
pub use mcp::{McpConfig, McpError, McpServer, McpServerType};
pub use model::{InvalidModelSpec, ModelArgs, ModelSpec};
pub use render::{Renderer, StreamPrinter, Timings, render_tools, render_usage};
