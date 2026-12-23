//! Middlewares for salomo agents.

pub mod auto_mode;
#[cfg(feature = "code-mode")]
pub mod code_mode;
pub mod tool_emulator;

pub use auto_mode::AutoMode;
#[cfg(feature = "code-mode")]
pub use code_mode::CodeMode;
pub use tool_emulator::ToolEmulator;
