// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use console::style;
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use salomo_core::{Agent, Conversation, Output};
use salomo_llm::Message;
use tokio::signal::ctrl_c;

use crate::render::{Renderer, StreamPrinter, render_tools};

/// Chats with `agent` until the user types `/exit` or `/quit`, or ends the
/// input with Ctrl-D or Ctrl-C. `/tools` lists the tools of the agent. While
/// the agent answers, Ctrl-C stops it instead.
///
/// `conversation` is the one to continue, e.g. with only a system message.
/// Agent errors are shown; only errors reading the input end the chat. A failed
/// or stopped turn is dropped from the conversation.
pub async fn chat<C: Sync, O: Output>(
    agent: &Agent<C, O>,
    ctx: &C,
    conversation: &mut Conversation,
    renderer: &Renderer,
) -> Result<(), ReadlineError> {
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

        conversation.messages.push(Message::user(text));
        let answered = tokio::select! {
            result = ask(agent, ctx, conversation, renderer) => match result {
                Ok(_) => true,
                Err(e) => {
                    print_error(&e);
                    false
                }
            },
            Ok(()) = ctrl_c() => {
                println!("{}", style("Stopped").dim());
                false
            }
        };
        if !answered {
            conversation.messages.pop();
        }
    }
}

/// Runs `agent` once on `conversation`, printing what `renderer` shows of its
/// replies and tool results as they come in, and the token usage. Returns the output of the run.
pub async fn ask<C: Sync, O: Output>(
    agent: &Agent<C, O>,
    ctx: &C,
    conversation: &mut Conversation,
    renderer: &Renderer,
) -> salomo_core::Result<O> {
    let mut printer = StreamPrinter::new(renderer);
    let response = agent
        .invoke_streaming(conversation, ctx, |event| printer.on_event(event))
        .await?;
    let timings = printer.finish();
    if let Some(usage) = &response.usage {
        print!("{}", renderer.render_usage(usage, &timings));
    }
    Ok(response.output)
}

pub fn print_error(error: &dyn std::error::Error) {
    eprintln!("{} {error}", style("Error:").bold().red());
}
