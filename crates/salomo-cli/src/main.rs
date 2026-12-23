use std::process::ExitCode;
use std::time::Duration;

use clap::Parser;
use console::style;
use indicatif::{ProgressBar, ProgressStyle};
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use salomo_core::{Agent, Event, ToolSet};
use salomo_llm::{
    ChatModel, GeminiProvider, LlamaCppProvider, LlmProvider, Message, OpenAIProvider, Role,
};
use termimad::crossterm::style::Attribute;
use termimad::{FmtText, MadSkin};

#[derive(Debug, Clone, Copy)]
enum Provider {
    OpenAI,
    LlamaCpp,
    Gemini,
}

const PROVIDERS: &[(&str, Provider)] = &[
    ("openai", Provider::OpenAI),
    ("llamacpp", Provider::LlamaCpp),
    ("gemini", Provider::Gemini),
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

struct Renderer {
    skin: MadSkin,
    reasoning_skin: MadSkin,
}

impl Renderer {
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

    /// Renders a message for the terminal, ending in a newline.
    fn render_message(&self, message: &Message) -> String {
        if message.role == Role::Tool {
            let content = message.content.as_deref().unwrap_or_default();
            return format!("{}\n", style(format!("  ↳ {content}")).dim());
        }

        let width = Some(termimad::terminal_size().0 as usize);
        let mut out = String::new();
        if let Some(reasoning) = message
            .reasoning_content
            .as_deref()
            .filter(|r| !r.is_empty())
        {
            out += &FmtText::from(&self.reasoning_skin, reasoning, width).to_string();
        }
        if let Some(content) = message.content.as_deref().filter(|c| !c.is_empty()) {
            out += &format!("{}\n", style("Assistant").bold().blue());
            out += &FmtText::from(&self.skin, content, width).to_string();
        }
        for call in message.tool_calls.iter().flatten() {
            out += &format!(
                "{}({})\n",
                style(format!("⚙ {}", call.function.name)).yellow(),
                style(&call.function.arguments).dim()
            );
        }
        out
    }
}

/// Shows the message being streamed in a live area and prints each message
/// once it is complete; between messages the live area shows a spinner.
struct Live<'r> {
    renderer: &'r Renderer,
    bar: ProgressBar,
}

impl<'r> Live<'r> {
    fn new(renderer: &'r Renderer) -> Self {
        let live = Self {
            renderer,
            bar: ProgressBar::new_spinner(),
        };
        live.bar.enable_steady_tick(Duration::from_millis(100));
        live.thinking();
        live
    }

    fn thinking(&self) {
        self.bar.set_style(ProgressStyle::default_spinner());
        self.bar.set_message("Thinking...");
    }

    fn on_event(&self, event: Event<'_>) {
        match event {
            Event::Delta { partial, .. } => {
                // Only the last lines that fit on the screen
                let rendered = self.renderer.render_message(partial);
                let height = termimad::terminal_size().1.saturating_sub(1).max(1) as usize;
                let lines: Vec<_> = rendered.lines().collect();
                let visible = lines[lines.len().saturating_sub(height)..].join("\n");
                self.bar
                    .set_style(ProgressStyle::with_template("{msg}").unwrap());
                self.bar.set_message(visible);
            }
            Event::Message(message) => {
                let rendered = self.renderer.render_message(message);
                self.bar.suspend(|| print!("{rendered}"));
                self.thinking();
            }
        }
    }

    fn finish(self) {
        self.bar.finish_and_clear();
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
    let renderer = Renderer::new();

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
        let live = Live::new(&renderer);
        let result = agent
            .invoke_streaming(&mut messages, &(), |event| live.on_event(event))
            .await
            .map(|_| ());
        live.finish();

        if let Err(e) = result {
            messages.pop();
            eprintln!("{} {e}", style("Error:").bold().red());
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
        Provider::Gemini => match GeminiProvider::from_env() {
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
