// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use salomo_cli::{McpConfig, ModelArgs, Renderer, chat, print_error};
use salomo_core::{Agent, Conversation};
use salomo_llm::Message;
use salomo_middleware::CodeMode;
use salomo_middleware::code_mode::{Pool, PoolConfig};

/// Simple chat client
#[derive(Debug, Parser)]
#[command(name = "salomo")]
struct Args {
    #[command(flatten)]
    model: ModelArgs,

    /// system prompt
    #[arg(short, long)]
    system: Option<String>,

    /// show tokens colored by their probability
    #[arg(long)]
    logprobs: bool,

    /// show the reasoning of the model
    #[arg(long)]
    show_reasoning: bool,

    /// show the tool calls and their results
    #[arg(long)]
    show_tools: bool,

    /// MCP server configuration [default: mcp.json, if it exists]
    #[arg(long, value_name = "FILE")]
    mcp: Option<PathBuf>,

    /// let the model call the tools by writing Python, run in a sandbox
    #[arg(long)]
    code_mode: bool,

    /// the monty program, running the code of the model
    #[arg(
        long,
        value_name = "PROGRAM",
        default_value = "monty",
        requires = "code_mode"
    )]
    monty: String,
}

const DEFAULT_MCP: &str = "mcp.json";

type BoxError = Box<dyn std::error::Error>;

async fn run(args: Args) -> Result<(), BoxError> {
    let model = args.model.chat_model()?;
    let code_mode = if args.code_mode {
        let pool = Pool::new(PoolConfig::subprocess(&args.monty)).await;
        let pool = pool.map_err(|e| format!("code mode: {e}"))?;
        Some(CodeMode::new(pool))
    } else {
        None
    };
    let mcp = args
        .mcp
        .or_else(|| Path::new(DEFAULT_MCP).exists().then(|| DEFAULT_MCP.into()));
    let toolsets = match mcp {
        Some(path) => McpConfig::load(path)?.connect().await?,
        None => Vec::new(),
    };
    let mut agent = Agent::builder(model)
        .toolsets(toolsets)
        .logprobs(args.logprobs);
    if let Some(code_mode) = code_mode {
        agent = agent.middleware(code_mode);
    }
    let agent = agent.build().await?;

    let system: Vec<_> = args.system.map(Message::system).into_iter().collect();
    let mut conversation = Conversation::from(system);
    let renderer = Renderer::default()
        .show_reasoning(args.show_reasoning)
        .show_tools(args.show_tools)
        .show_speeds(args.model.moa.is_empty());
    let result = chat(&agent, &(), &mut conversation, &renderer).await;
    agent.close().await;
    Ok(result?)
}

#[tokio::main]
async fn main() -> ExitCode {
    dotenvy::dotenv().ok();
    match run(Args::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            print_error(&*e);
            ExitCode::FAILURE
        }
    }
}
