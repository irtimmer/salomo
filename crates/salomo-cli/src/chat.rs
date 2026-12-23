//! Chatting with an agent in the terminal.

use console::style;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use salomo_core::{Agent, Output};
use salomo_llm::{LlmProvider, Message};

use crate::render::{Renderer, StreamPrinter, render_tools};

/// Chats with `agent` until the user types `/exit` or `/quit`, or ends the
/// input with Ctrl-D or Ctrl-C. `/tools` lists the tools of the agent.
///
/// `messages` is the history to continue, e.g. a system message, and holds
/// the whole conversation afterwards. Agent errors are shown and drop the
/// failed turn; only errors reading the input end the chat.
pub async fn chat<P, C, O>(
    agent: &Agent<P, C, O>,
    ctx: &C,
    messages: &mut Vec<Message>,
    renderer: &Renderer,
) -> Result<(), ReadlineError>
where
    P: LlmProvider,
    C: Sync,
    O: Output,
{
    let mut editor = DefaultEditor::new()?;

    loop {
        let text = match editor.readline(&format!("{}: ", style("You").bold().green())) {
            Ok(text) => text,
            Err(ReadlineError::Interrupted | ReadlineError::Eof) => {
                println!();
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        match text.trim() {
            "/exit" | "/quit" => return Ok(()),
            "/tools" => {
                print!("{}", render_tools(agent.tools()));
                continue;
            }
            "" => continue,
            _ => {}
        }

        messages.push(Message::user(text));
        if let Err(e) = ask(agent, ctx, messages, renderer).await {
            messages.pop();
            print_error(&e);
        }
    }
}

/// Runs `agent` once on `messages`, printing what `renderer` shows of its
/// replies and tool results as they come in, and the token usage. Returns the output of the run.
pub async fn ask<P, C, O>(
    agent: &Agent<P, C, O>,
    ctx: &C,
    messages: &mut Vec<Message>,
    renderer: &Renderer,
) -> salomo_core::Result<O>
where
    P: LlmProvider,
    C: Sync,
    O: Output,
{
    let mut printer = StreamPrinter::new(renderer);
    let response = agent
        .invoke_streaming(messages, ctx, |event| printer.on_event(event))
        .await?;
    let timings = printer.finish();
    if let Some(usage) = &response.usage {
        print!("{}", renderer.render_usage(usage, &timings));
    }
    Ok(response.output)
}

/// Prints an error in the style of the chat.
pub fn print_error(error: &dyn std::error::Error) {
    eprintln!("{} {error}", style("Error:").bold().red());
}
