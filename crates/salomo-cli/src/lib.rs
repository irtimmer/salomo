//! Terminal front end for salomo agents: an interactive chat, live rendering
//! of streamed replies, and choosing a model as `<provider>/<model>`.

pub mod chat;
pub mod model;
pub mod render;

pub use chat::{chat, print_error};
pub use model::{InvalidModelSpec, ModelSpec};
pub use render::{Renderer, StreamPrinter};
