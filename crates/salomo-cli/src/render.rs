//! Rendering messages to the terminal.

use std::time::Duration;

use console::style;
use indicatif::{ProgressBar, ProgressStyle};
use salomo_core::Event;
use salomo_llm::{Message, Role};
use termimad::crossterm::style::Attribute;
use termimad::{FmtText, MadSkin};

/// Renders messages for the terminal.
pub struct Renderer {
    skin: MadSkin,
    reasoning_skin: MadSkin,
}

impl Default for Renderer {
    fn default() -> Self {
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
}

impl Renderer {
    /// Renders a message for the terminal, ending in a newline.
    pub fn render_message(&self, message: &Message) -> String {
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

    pub fn print_message(&self, message: &Message) {
        print!("{}", self.render_message(message));
    }
}

/// Shows the message being streamed in a live area and prints each message
/// once it is complete; between messages the live area shows a spinner.
///
/// Pass its [`on_event`](StreamPrinter::on_event) to
/// [`Agent::invoke_streaming`](salomo_core::Agent::invoke_streaming); the live
/// area is cleared when the printer is dropped.
pub struct StreamPrinter<'r> {
    renderer: &'r Renderer,
    bar: ProgressBar,
}

impl<'r> StreamPrinter<'r> {
    pub fn new(renderer: &'r Renderer) -> Self {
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

    pub fn on_event(&self, event: Event<'_>) {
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
}

impl Drop for StreamPrinter<'_> {
    fn drop(&mut self) {
        self.bar.finish_and_clear();
    }
}
