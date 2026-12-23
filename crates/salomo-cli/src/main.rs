use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use console::style;
use indicatif::ProgressBar;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use salomo_core::{Agent, ToolSet};
use salomo_llm::{ChatModel, LlamaCppProvider, LlmProvider, Message, OpenAIProvider, Role};
use termimad::MadSkin;
use termimad::crossterm::style::Attribute;

#[derive(Debug, Clone, Copy)]
enum Provider {
    OpenAI,
    LlamaCpp,
}

const PROVIDERS: &[(&str, Provider)] = &[
    ("openai", Provider::OpenAI),
    ("llamacpp", Provider::LlamaCpp),
];

fn parse_model(value: &str) -> Result<(Provider, String), String> {
    value
        .split_once('/')
        .and_then(|(provider, model)| {
            PROVIDERS
                .iter()
                .find(|(name, _)| *name == provider)
                .map(|&(_, provider)| (provider, model.to_owned()))
        })
        .ok_or_else(|| {
            let names: Vec<_> = PROVIDERS.iter().map(|(name, _)| *name).collect();
            format!(
                "model must be in the form <provider>/<model> with provider one of: {}",
                names.join(", ")
            )
        })
}

/// Simple chat client
#[derive(Debug, Parser)]
#[command(name = "salomo")]
struct Args {
    /// model as <provider>/<model>, e.g. openai/gpt-4o or llamacpp/qwen
    #[arg(short, long, value_parser = parse_model, default_value = "llamacpp/default")]
    model: (Provider, String),

    /// system prompt
    #[arg(short, long)]
    system: Option<String>,
}

struct Printer {
    skin: MadSkin,
    reasoning_skin: MadSkin,
}

impl Printer {
    fn new() -> Self {
        let mut reasoning_skin = MadSkin::default();
        reasoning_skin
            .paragraph
            .compound_style
            .add_attr(Attribute::Dim);
        reasoning_skin
            .paragraph
            .compound_style
            .add_attr(Attribute::Italic);
        Self {
            skin: MadSkin::default(),
            reasoning_skin,
        }
    }

    fn print_message(&self, message: &Message) {
        if message.role == Role::Tool {
            let content = message.content.as_deref().unwrap_or_default();
            println!("{}", style(format!("  ↳ {content}")).dim());
            return;
        }

        if let Some(reasoning) = message
            .reasoning_content
            .as_deref()
            .filter(|r| !r.is_empty())
        {
            self.reasoning_skin.print_text(reasoning);
        }
        if let Some(content) = message.content.as_deref().filter(|c| !c.is_empty()) {
            println!("{}", style("Assistant").bold().blue());
            self.skin.print_text(content);
        }
        for call in message.tool_calls.iter().flatten() {
            println!(
                "{}({})",
                style(format!("⚙ {}", call.function.name)).yellow(),
                style(&call.function.arguments).dim()
            );
        }
    }
}

type BoxError = Box<dyn std::error::Error>;

async fn chat(
    provider: impl LlmProvider,
    model_name: String,
    system: Option<String>,
) -> Result<(), BoxError> {
    let toolsets: Vec<Box<dyn ToolSet>> = Vec::new();
    let agent = Agent::new(ChatModel::new(provider, model_name), toolsets).await?;
    let result = chat_loop(&agent, system).await;
    agent.close().await;
    result
}

async fn chat_loop(
    agent: &Agent<impl LlmProvider>,
    system: Option<String>,
) -> Result<(), BoxError> {
    let mut editor = DefaultEditor::new()?;
    let printer = Printer::new();

    let mut messages = Vec::new();
    if let Some(system) = system {
        messages.push(Message::system(system));
    }

    loop {
        let text = match editor.readline(&format!("{}: ", style("You").bold().green())) {
            Ok(text) => text,
            Err(ReadlineError::Interrupted | ReadlineError::Eof) => {
                println!();
                break;
            }
            Err(e) => return Err(e.into()),
        };
        if matches!(text.trim(), "/exit" | "/quit") {
            break;
        }
        if text.trim().is_empty() {
            continue;
        }

        messages.push(Message::user(text));
        let spinner = ProgressBar::new_spinner().with_message("Thinking...");
        spinner.enable_steady_tick(Duration::from_millis(100));
        let result = agent.invoke(&mut messages, &()).await;
        spinner.finish_and_clear();

        match result {
            Ok(new_messages) => {
                for message in new_messages {
                    printer.print_message(message);
                }
            }
            Err(e) => {
                messages.pop();
                eprintln!("{} {e}", style("Error:").bold().red());
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> ExitCode {
    dotenvy::dotenv().ok();
    let args = Args::parse();
    let ((provider, model), system) = (args.model, args.system);

    let result = match provider {
        Provider::OpenAI => match OpenAIProvider::from_env() {
            Ok(provider) => chat(provider, model, system).await,
            Err(e) => Err(e.into()),
        },
        Provider::LlamaCpp => match LlamaCppProvider::from_env() {
            Ok(provider) => chat(provider, model, system).await,
            Err(e) => Err(e.into()),
        },
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{} {e}", style("Error:").bold().red());
            ExitCode::FAILURE
        }
    }
}
