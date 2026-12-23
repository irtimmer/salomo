use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use salomo_cli::{McpConfig, ModelSpec, chat, print_error};
use salomo_core::Agent;
use salomo_llm::{Message, MixtureModel};

/// Simple chat client
#[derive(Debug, Parser)]
#[command(name = "salomo")]
struct Args {
    /// model as <provider>/<model>, e.g. openai/gpt-4o or llamacpp/qwen
    #[arg(short, long, default_value = "llamacpp/default")]
    model: ModelSpec,

    /// comma separated proposers for a mixture of agents, merged by --model
    #[arg(long, value_name = "MODELS", value_delimiter = ',')]
    moa: Vec<ModelSpec>,

    /// how often the proposers refine their answers
    #[arg(long, default_value_t = 0, requires = "moa")]
    rounds: usize,

    /// system prompt
    #[arg(short, long)]
    system: Option<String>,

    /// show tokens colored by their probability
    #[arg(long)]
    logprobs: bool,

    /// MCP server configuration [default: mcp.json, if it exists]
    #[arg(long, value_name = "FILE")]
    mcp: Option<PathBuf>,
}

const DEFAULT_MCP: &str = "mcp.json";

type BoxError = Box<dyn std::error::Error>;

async fn run(args: Args) -> Result<(), BoxError> {
    let mut model = MixtureModel::new(args.model.chat_model()?).rounds(args.rounds);
    for proposer in &args.moa {
        model = model.proposer(proposer.chat_model()?);
    }
    let mcp = args
        .mcp
        .or_else(|| Path::new(DEFAULT_MCP).exists().then(|| DEFAULT_MCP.into()));
    let toolsets = match mcp {
        Some(path) => McpConfig::load(path)?.connect().await?,
        None => Vec::new(),
    };
    let agent = Agent::new(model.into(), toolsets)
        .await?
        .logprobs(args.logprobs);

    let mut messages: Vec<_> = args.system.map(Message::system).into_iter().collect();
    let result = chat(&agent, &(), &mut messages).await;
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
