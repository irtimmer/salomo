// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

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
