//! Rendering messages to the terminal.

use std::time::Duration;

use console::{measure_text_width, style, truncate_str};
use indicatif::{ProgressBar, ProgressStyle};
use salomo_core::Event;
use salomo_llm::{Choice, Message, Role, TokenLogprob, Tool, Usage};
use termimad::crossterm::style::Attribute;
use termimad::{FmtText, MadSkin};

/// Renders messages for the terminal, by default without their reasoning, tool
/// calls and tool results.
pub struct Renderer {
    skin: MadSkin,
    reasoning_skin: MadSkin,
    show_reasoning: bool,
    show_tools: bool,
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
            show_reasoning: false,
            show_tools: false,
        }
    }
}

impl Renderer {
    /// Whether to show the reasoning of the model.
    pub fn show_reasoning(mut self, show: bool) -> Self {
        self.show_reasoning = show;
        self
    }

    /// Whether to show the tool calls and their results.
    pub fn show_tools(mut self, show: bool) -> Self {
        self.show_tools = show;
        self
    }

    /// Renders a message for the terminal, ending in a newline; empty if
    /// nothing of it is shown.
    pub fn render_message(&self, message: &Message) -> String {
        self.render(message, &[])
    }

    /// Renders a reply like [`Renderer::render_message`], but if it has
    /// logprobs, with its tokens colored by probability instead of as Markdown.
    pub fn render_choice(&self, choice: &Choice) -> String {
        let logprobs = choice.logprobs.as_ref();
        let tokens = logprobs.and_then(|l| l.content.as_deref());
        self.render(&choice.message, tokens.unwrap_or_default())
    }

    fn render(&self, message: &Message, tokens: &[TokenLogprob]) -> String {
        if message.role == Role::Tool {
            if !self.show_tools {
                return String::new();
            }
            let content = message.content.as_deref().unwrap_or_default();
            return format!("{}\n", style(format!("  ↳ {content}")).dim());
        }

        let width = termimad::terminal_size().0 as usize;
        let mut out = String::new();
        if let Some(reasoning) = message
            .reasoning_content
            .as_deref()
            .filter(|r| self.show_reasoning && !r.is_empty())
        {
            out += &FmtText::from(&self.reasoning_skin, reasoning, Some(width)).to_string();
        }
        if let Some(content) = message.content.as_deref().filter(|c| !c.is_empty()) {
            out += &format!("{}\n", style("Assistant").bold().blue());
            out += &match color_tokens(content, tokens, width) {
                Some(colored) => colored + "\n",
                None => FmtText::from(&self.skin, content, Some(width)).to_string(),
            };
        }
        let calls = message.tool_calls.iter().flatten();
        for call in calls.filter(|_| self.show_tools) {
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

/// Renders the tools with their parameters and the first line of their
/// description, ending in a newline.
pub fn render_tools(tools: &[Tool]) -> String {
    if tools.is_empty() {
        return format!("{}\n", style("No tools defined").dim());
    }

    let width = termimad::terminal_size().0 as usize;
    let mut out = String::new();
    for tool in tools {
        let function = &tool.function;
        let parameters = function.parameters.as_ref();
        let properties = parameters.and_then(|p| p.get("properties")?.as_object());
        let names: Vec<_> = properties
            .into_iter()
            .flatten()
            .map(|(n, _)| &**n)
            .collect();
        out += &format!(
            "{}({})\n",
            style(&function.name).yellow(),
            style(names.join(", ")).dim()
        );

        let description = function.description.as_deref().unwrap_or_default();
        if let Some(line) = description.trim().lines().next() {
            let line = format!("  {line}");
            out += &format!("{}\n", style(truncate_str(&line, width, "…")).dim());
        }
    }
    out
}

/// Renders the token usage as a dimmed line, ending in a newline.
///
/// The completion is split into thinking and output if the provider reports
/// the reasoning tokens.
pub fn render_usage(usage: &Usage) -> String {
    let prompt = usage.prompt_tokens_details.as_ref();
    let cached = prompt.map_or(0, |details| details.cached_tokens);
    let completion = match &usage.completion_tokens_details {
        Some(details) => {
            let thinking = details.reasoning_tokens;
            let output = usage.completion_tokens.saturating_sub(thinking);
            format!("{thinking} thinking, {output} output")
        }
        None => format!("{} completion", usage.completion_tokens),
    };

    let line = format!(
        "tokens: {} total ({} input, {cached} cached, {completion})",
        usage.total_tokens,
        usage.prompt_tokens.saturating_sub(cached),
    );
    format!("{}\n", style(line).dim())
}

/// Colors the parts of `content` by the probability of the tokens they are
/// from, wrapped to `width` columns.
///
/// The tokens may include more than the content, such as the reasoning before
/// it. Returns `None` if the content is not found in the tokens.
fn color_tokens(content: &str, tokens: &[TokenLogprob], width: usize) -> Option<String> {
    // Compared as bytes, because a character can be split over tokens
    let bytes: Vec<u8> = tokens.iter().flat_map(token_bytes).copied().collect();
    let start = bytes
        .windows(content.len())
        .rposition(|window| window == content.as_bytes())?;

    let content = wrap(content, width);
    let mut out = String::new();
    let mut token_end = 0;
    let mut colored = 0;
    for token in tokens {
        token_end += token_bytes(token).len();
        // A split character gets the color of its first token
        let end = content.ceil_char_boundary(token_end.saturating_sub(start));
        if end > colored {
            let (red, green, blue) = probability_color(token.logprob);
            // Each line on its own, so that the lines can be split
            for line in content[colored..end].split_inclusive('\n') {
                out += &style(line).true_color(red, green, blue).to_string();
            }
            colored = end;
        }
    }
    Some(out)
}

/// Wraps at spaces, replacing them by newlines so that byte offsets stay valid.
fn wrap(text: &str, width: usize) -> String {
    let mut out = String::with_capacity(text.len());
    let mut column = 0;
    for word in text.split_inclusive([' ', '\n']) {
        if column + measure_text_width(word.trim_end()) > width && out.ends_with(' ') {
            out.pop();
            out.push('\n');
            column = 0;
        }
        out += word;
        column = match word.ends_with('\n') {
            true => 0,
            false => column + measure_text_width(word),
        };
    }
    out
}

fn token_bytes(token: &TokenLogprob) -> &[u8] {
    token.bytes.as_deref().unwrap_or(token.token.as_bytes())
}

/// Red for unlikely tokens, through yellow, to green for near-certain ones.
fn probability_color(logprob: f64) -> (u8, u8, u8) {
    let p = logprob.exp();
    let channel = |x: f64| (255.0 * x.min(1.0)).round() as u8;
    (channel(2.0 * (1.0 - p)), channel(2.0 * p), 60)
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
                let rendered = self.renderer.render_choice(partial);
                if rendered.is_empty() {
                    return self.thinking();
                }
                // Only the last lines that fit on the screen
                let height = termimad::terminal_size().1.saturating_sub(1).max(1) as usize;
                let lines: Vec<_> = rendered.lines().collect();
                let visible = lines[lines.len().saturating_sub(height)..].join("\n");
                self.bar
                    .set_style(ProgressStyle::with_template("{msg}").unwrap());
                self.bar.set_message(visible);
            }
            Event::Reply(choice) => self.print(&self.renderer.render_choice(choice)),
            Event::ToolResult(message) => self.print(&self.renderer.render_message(message)),
        }
    }

    fn print(&self, rendered: &str) {
        self.bar.suspend(|| print!("{rendered}"));
        self.thinking();
    }
}

impl Drop for StreamPrinter<'_> {
    fn drop(&mut self) {
        self.bar.finish_and_clear();
    }
}
