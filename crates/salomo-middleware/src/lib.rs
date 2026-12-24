// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Middlewares for salomo agents.

pub mod auto_mode;
#[cfg(feature = "code-mode")]
pub mod code_mode;
pub mod tool_emulator;

pub use auto_mode::AutoMode;
#[cfg(feature = "code-mode")]
pub use code_mode::CodeMode;
pub use tool_emulator::ToolEmulator;
