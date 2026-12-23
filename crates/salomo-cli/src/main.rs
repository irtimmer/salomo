use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use console::style;
use indicatif::ProgressBar;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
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

async fn chat(
    provider: impl LlmProvider,
    model_name: String,
    system: Option<String>,
) -> rustyline::Result<()> {
    let model = ChatModel::new(provider, model_name);
    let mut editor = DefaultEditor::new()?;
    let skin = MadSkin::default();
    let mut reasoning_skin = MadSkin::default();
    reasoning_skin
        .paragraph
        .compound_style
        .add_attr(Attribute::Dim);
    reasoning_skin
        .paragraph
        .compound_style
        .add_attr(Attribute::Italic);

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
            Err(e) => return Err(e),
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
        let result = model.completion(&messages, &[], None, None).await;
        spinner.finish_and_clear();

        let reply = match result {
            Ok(response) => response.choices.into_iter().next().map(|c| c.message),
            Err(e) => {
                messages.pop();
                eprintln!("{} {e}", style("Error:").bold().red());
                continue;
            }
        };
        let Some(reply) = reply else {
            messages.pop();
            eprintln!("{} response has no choices", style("Error:").bold().red());
            continue;
        };

        messages.push(Message {
            role: Role::Assistant,
            content: reply.content.clone(),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        });
        if let Some(reasoning) = &reply.reasoning_content {
            reasoning_skin.print_text(reasoning);
        }
        println!("{}", style("Assistant").bold().blue());
        skin.print_text(reply.content.as_deref().unwrap_or_default());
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
            Ok(provider) => chat(provider, model, system)
                .await
                .map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        },
        Provider::LlamaCpp => match LlamaCppProvider::from_env() {
            Ok(provider) => chat(provider, model, system)
                .await
                .map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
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
