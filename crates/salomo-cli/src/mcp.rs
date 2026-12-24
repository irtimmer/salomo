// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! MCP servers configured in an `mcp.json` file.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs, io};

use salomo_core::{BoxError, McpToolSet, ToolSet};
use serde::Deserialize;

/// The environment variables passed on to servers. The others may hold
/// secrets, such as the API keys of the model providers.
const INHERITED_ENV: &[&str] = if cfg!(windows) {
    &[
        "APPDATA",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "PATH",
        "PATHEXT",
        "PROCESSOR_ARCHITECTURE",
        "SYSTEMDRIVE",
        "SYSTEMROOT",
        "TEMP",
        "USERNAME",
        "USERPROFILE",
    ]
} else {
    &["HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER"]
};

#[derive(Debug, thiserror::Error)]
pub enum McpError {
    #[error("{}: {source}", path.display())]
    Read { path: PathBuf, source: io::Error },
    #[error("{}: {source}", path.display())]
    Parse {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("MCP server {name:?}: {source}")]
    Connect { name: String, source: BoxError },
}

/// The servers of an `mcp.json` file, in the layout of VS Code (`servers`) or
/// that of Claude Desktop and Cursor (`mcpServers`).
#[derive(Debug, Clone, Deserialize)]
pub struct McpConfig {
    #[serde(alias = "mcpServers")]
    pub servers: BTreeMap<String, McpServer>,
}

/// A server reached over HTTP (`url`) or started as a subprocess (`command`).
#[derive(Debug, Clone, Deserialize)]
pub struct McpServer {
    /// Follows from whether there is a `url` or a `command` if not given.
    pub r#type: Option<McpServerType>,

    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,

    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    pub cwd: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum McpServerType {
    Stdio,
    #[serde(alias = "streamable-http", alias = "streamableHttp")]
    Http,
}

impl McpConfig {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, McpError> {
        let path = path.as_ref();
        let json = fs::read_to_string(path).map_err(|source| McpError::Read {
            path: path.to_owned(),
            source,
        })?;
        serde_json::from_str(&json).map_err(|source| McpError::Parse {
            path: path.to_owned(),
            source,
        })
    }

    pub async fn connect<C: Sync>(&self) -> Result<Vec<Box<dyn ToolSet<C>>>, McpError> {
        let mut toolsets: Vec<Box<dyn ToolSet<C>>> = Vec::new();
        for (name, server) in &self.servers {
            let toolset = server.connect().await.map_err(|source| McpError::Connect {
                name: name.clone(),
                source,
            })?;
            toolsets.push(Box::new(toolset));
        }
        Ok(toolsets)
    }
}

impl McpServer {
    pub async fn connect(&self) -> Result<McpToolSet, BoxError> {
        use McpServerType::{Http, Stdio};

        match (self.r#type, &self.url, &self.command) {
            (None | Some(Http), Some(url), _) => McpToolSet::http(url, &self.headers).await,
            (None | Some(Stdio), _, Some(command)) => {
                McpToolSet::stdio(self.process(command)).await
            }
            (Some(Http), None, _) => Err("missing \"url\"".into()),
            (Some(Stdio), _, None) => Err("missing \"command\"".into()),
            (None, None, None) => Err("missing \"url\" or \"command\"".into()),
        }
    }

    fn process(&self, command: &str) -> Command {
        let inherited = INHERITED_ENV
            .iter()
            .filter_map(|name| Some((name, env::var_os(name)?)));
        let mut process = Command::new(command);
        process
            .args(&self.args)
            .env_clear()
            .envs(inherited)
            .envs(&self.env);
        if let Some(cwd) = &self.cwd {
            process.current_dir(cwd);
        }
        process
    }
}
