// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::collections::HashMap;
use std::process::Command;

use async_trait::async_trait;
use rmcp::model::{CallToolRequestParams, CallToolResult};
use rmcp::service::RunningService;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{IntoTransport, StreamableHttpClientTransport, TokioChildProcess};
use rmcp::{RoleClient, ServiceExt};
use salomo_llm as llm;
use serde_json::{Map, Value};

use super::{BoxError, ToolResult, ToolSet};

/// Offers the tools of an MCP server to an agent.
///
/// The connection stays open until the toolset is closed or dropped.
pub struct McpToolSet {
    client: RunningService<RoleClient, ()>,
}

impl McpToolSet {
    pub async fn connect<T, E, A>(transport: T) -> Result<Self, BoxError>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let client = ().serve(transport).await?;
        Ok(Self { client })
    }

    /// Connects to a Streamable HTTP server, sending `headers` with every request.
    pub async fn http(url: &str, headers: &HashMap<String, String>) -> Result<Self, BoxError> {
        let headers = headers
            .iter()
            .map(|(name, value)| Ok((name.parse()?, value.parse()?)))
            .collect::<Result<_, BoxError>>()?;
        let config = StreamableHttpClientTransportConfig::with_uri(url).custom_headers(headers);
        Self::connect(StreamableHttpClientTransport::from_config(config)).await
    }

    /// Starts a server as a subprocess, talking over its stdin and stdout.
    pub async fn stdio(command: Command) -> Result<Self, BoxError> {
        let command = tokio::process::Command::from(command);
        Self::connect(TokioChildProcess::new(command)?).await
    }
}

#[async_trait]
impl<C: Sync> ToolSet<C> for McpToolSet {
    async fn list_tools(&self) -> Result<Vec<llm::Tool>, BoxError> {
        let tools = self.client.list_all_tools().await?;
        Ok(tools.into_iter().map(describe).collect())
    }

    async fn call(&self, name: &str, args: Map<String, Value>, _: &C) -> ToolResult {
        let params = CallToolRequestParams::new(name.to_owned()).with_arguments(args);
        let result = match self.client.call_tool(params).await {
            Ok(result) => result,
            Err(e) => return ToolResult::Failed(e.to_string()),
        };
        let output = text(&result);
        match result.is_error {
            Some(true) if output.is_empty() => ToolResult::Failed("tool call failed".to_owned()),
            Some(true) => ToolResult::Failed(output),
            _ => ToolResult::Success(output),
        }
    }

    async fn close(&mut self) {
        // Only fails if the connection task panicked, there is nothing left to close then
        let _ = self.client.close().await;
    }
}

fn describe(tool: rmcp::model::Tool) -> llm::Tool {
    let description = tool.description.map(Into::into);
    let output_schema = tool.output_schema.map(|schema| (*schema).clone());
    llm::Tool {
        output_schema,
        ..llm::Tool::new(tool.name, description, (*tool.input_schema).clone())
    }
}

/// The structured content of a result as JSON, which is what the output schema
/// describes, or else its text.
fn text(result: &CallToolResult) -> String {
    if let Some(content) = &result.structured_content {
        return content.to_string();
    }
    let blocks = result.content.iter().filter_map(|block| block.as_text());
    let texts: Vec<_> = blocks.map(|block| block.text.as_str()).collect();
    texts.join("\n")
}
