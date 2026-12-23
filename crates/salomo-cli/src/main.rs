use std::process::ExitCode;

use clap::Parser;
use salomo_cli::{ModelSpec, chat, print_error};
use salomo_core::{Agent, ToolSet};
use salomo_llm::Message;

/// Simple chat client
#[derive(Debug, Parser)]
#[command(name = "salomo")]
struct Args {
    /// model as <provider>/<model>, e.g. openai/gpt-4o or llamacpp/qwen
    #[arg(short, long, default_value = "llamacpp/default")]
    model: ModelSpec,

    /// system prompt
    #[arg(short, long)]
    system: Option<String>,

    /// show tokens colored by their probability
    #[arg(long)]
    logprobs: bool,
}

type BoxError = Box<dyn std::error::Error>;

async fn run(args: Args) -> Result<(), BoxError> {
    let toolsets: Vec<Box<dyn ToolSet>> = Vec::new();
    let agent = Agent::new(args.model.chat_model()?, toolsets)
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
