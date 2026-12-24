//! Rendering messages to the terminal.

use std::time::{Duration, Instant};

use console::{StyledObject, measure_text_width, style, truncate_str};
use indicatif::{ProgressBar, ProgressStyle};
use salomo_core::Event;
use salomo_llm::{AssistantMessage, Choice, Delta, Message, TokenLogprob, Tool, ToolCall, Usage};
use termimad::crossterm::style::Attribute;
use termimad::{FmtText, MadSkin};

/// Renders messages for the terminal, by default without their reasoning, tool
/// calls and tool results.
pub struct Renderer {
    skin: MadSkin,
    reasoning_skin: MadSkin,
    show_reasoning: bool,
    show_tools: bool,
    show_speeds: bool,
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
            show_speeds: true,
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

    /// Whether to show the speeds with the token usage; on by default. They are
    /// wrong for a mixture of models: its usage is that of all models, but only
    /// the last one is timed.
    pub fn show_speeds(mut self, show: bool) -> Self {
        self.show_speeds = show;
        self
    }

    /// Renders the token usage of a run with, if shown, its speeds.
    pub fn render_usage(&self, usage: &Usage, timings: &Timings) -> String {
        render_usage(usage, self.show_speeds.then_some(timings))
    }

    /// Renders a message for the terminal, ending in a newline; empty if
    /// nothing of it is shown.
    pub fn render_message(&self, message: &Message) -> String {
        match message {
            Message::System { content } => {
                self.render_text(style("System").bold(), &content.text())
            }
            Message::User { content } => {
                self.render_text(style("You").bold().green(), &content.text())
            }
            Message::Assistant(reply) => self.render_reply(reply, &[]),
            Message::Tool { content, .. } if self.show_tools => {
                format!("{}\n", style(format!("  ↳ {}", content.text())).dim())
            }
            Message::Tool { .. } => String::new(),
        }
    }

    /// Renders a reply like [`Renderer::render_message`], but if it has
    /// logprobs, with its tokens colored by probability instead of as Markdown.
    pub fn render_choice(&self, choice: &Choice) -> String {
        let logprobs = choice.logprobs.as_ref();
        let tokens = logprobs.and_then(|l| l.content.as_deref());
        self.render_reply(&choice.message, tokens.unwrap_or_default())
    }

    fn render_text(&self, author: StyledObject<&str>, text: &str) -> String {
        let width = termimad::terminal_size().0 as usize;
        format!("{author}\n{}", FmtText::from(&self.skin, text, Some(width)))
    }

    fn render_reply(&self, message: &AssistantMessage, tokens: &[TokenLogprob]) -> String {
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
        for call in message.tool_calls.iter().flatten() {
            out += &self.render_call(call, "");
        }
        out
    }

    fn render_call(&self, call: &ToolCall, indent: &str) -> String {
        if !self.show_tools {
            return String::new();
        }
        format!(
            "{indent}{}({})\n",
            style(format!("⚙ {}", call.function.name)).yellow(),
            style(&call.function.arguments).dim()
        )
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
/// the reasoning tokens. With `timings` it includes the speeds: of the prefill
/// for the input that was not cached, and of the decoding.
pub fn render_usage(usage: &Usage, timings: Option<&Timings>) -> String {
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

    let input = usage.prompt_tokens.saturating_sub(cached);
    let mut line = format!(
        "tokens: {} total ({input} input, {cached} cached, {completion})",
        usage.total_tokens,
    );
    if let Some(timings) = timings {
        // The first token of each reply is part of the prefill
        let decoded = usage.completion_tokens.saturating_sub(timings.replies);
        if let Some(speed) = speed(input, timings.prefill) {
            line += &format!(", prefill {speed}");
        }
        if let Some(speed) = speed(decoded, timings.decoding) {
            line += &format!(", decoding {speed}");
        }
    }
    format!("{}\n", style(line).dim())
}

/// `None` if there is nothing to measure.
fn speed(tokens: u64, time: Duration) -> Option<String> {
    let known = tokens > 0 && !time.is_zero();
    known.then(|| format!("{:.1} tokens/s", tokens as f64 / time.as_secs_f64()))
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

/// How long tokens have to come in before their speed is shown live.
const MIN_SPEED_TIME: Duration = Duration::from_millis(500);

/// How long the model took during a run, measured from its events.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    /// Until the first token of each reply, including the network latency.
    pub prefill: Duration,
    /// From the first until the last token of each reply.
    pub decoding: Duration,
    /// The number of replies these are the sums of.
    pub replies: u64,
}

/// The reply being received.
struct Progress {
    /// When the model was called.
    start: Instant,
    /// When the first and the last token came in.
    received: Option<(Instant, Instant)>,
    /// Counted as one per delta, as the usage only comes at the end.
    tokens: u64,
}

impl Progress {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            received: None,
            tokens: 0,
        }
    }

    fn add(&mut self, delta: &Delta) {
        let texts = [&delta.content, &delta.reasoning_content];
        let has_text = texts.into_iter().flatten().any(|text| !text.is_empty());
        if has_text || delta.tool_calls.is_some() {
            let now = Instant::now();
            let first = self.received.map_or(now, |(first, _)| first);
            self.received = Some((first, now));
            self.tokens += 1;
        }
    }
}

/// Shows the message being streamed in a live area and prints each message
/// once it is complete. Below it a spinner shows the tokens received so far, or
/// the tools that are running.
///
/// Pass its [`on_event`](StreamPrinter::on_event) to
/// [`Agent::invoke_streaming`](salomo_core::Agent::invoke_streaming). When the
/// printer is dropped, the live area is cleared and a message that was not
/// completed is printed as far as it came.
pub struct StreamPrinter<'r> {
    renderer: &'r Renderer,
    bar: ProgressBar,
    progress: Progress,
    timings: Timings,
    /// The message being streamed, as rendered so far.
    partial: String,
    /// The calls without a result yet.
    running: Vec<ToolCall>,
}

impl<'r> StreamPrinter<'r> {
    pub fn new(renderer: &'r Renderer) -> Self {
        let live = Self {
            renderer,
            bar: ProgressBar::new_spinner(),
            progress: Progress::new(),
            timings: Timings::default(),
            partial: String::new(),
            running: Vec::new(),
        };
        let style = ProgressStyle::with_template("{prefix}{spinner} {msg}");
        live.bar.set_style(style.expect("the template is valid"));
        live.bar.enable_steady_tick(Duration::from_millis(100));
        live.update();
        live
    }

    /// Clears the live area, giving the timings of the run.
    pub fn finish(self) -> Timings {
        self.timings
    }

    /// Shows the message being streamed with the status below it.
    fn update(&self) {
        let text = &self.partial;
        let mut status = String::new();
        if !self.running.is_empty() {
            let names = self.running.iter().map(|call| &*call.function.name);
            status = format!("Running {}...", names.collect::<Vec<_>>().join(", "));
        } else if text.is_empty() {
            status += "Thinking... ";
        }
        if let Some((first, last)) = self.progress.received {
            let tokens = self.progress.tokens;
            status += &format!("{tokens} tokens");
            // The first tokens may come in at once, which says little
            let time = last - first;
            if time >= MIN_SPEED_TIME
                && let Some(speed) = speed(tokens - 1, time)
            {
                status += &format!(", {speed}");
            }
        }

        // Only the last lines that fit on the screen
        let height = termimad::terminal_size().1.saturating_sub(2).max(1) as usize;
        let lines: Vec<_> = text.lines().collect();
        let visible = &lines[lines.len().saturating_sub(height)..];
        let prefix: String = visible.iter().flat_map(|line| [line, "\n"]).collect();
        self.bar.set_prefix(prefix);
        self.bar.set_message(status);
    }

    pub fn on_event(&mut self, event: Event<'_>) {
        match event {
            Event::Delta { delta, partial } => {
                self.progress.add(delta);
                self.partial = self.renderer.render_choice(partial);
                self.update();
            }
            Event::Retry => {
                self.progress = Progress::new();
                self.partial.clear();
                self.update();
            }
            Event::Reply(choice) => {
                if let Some((first, last)) = self.progress.received {
                    self.timings.prefill += first - self.progress.start;
                    self.timings.decoding += last - first;
                    self.timings.replies += 1;
                }
                self.running = choice.message.tool_calls.clone().unwrap_or_default();
                self.print(&self.renderer.render_choice(choice));
            }
            // Made by a script: the others are already shown as part of the reply
            Event::ToolStart(call) if self.running.iter().all(|c| c.id != call.id) => {
                let rendered = self.renderer.render_call(call, "  ");
                self.bar.suspend(|| print!("{rendered}"));
            }
            Event::ToolStart(_) => {}
            Event::ToolResult(message) => {
                if let Message::Tool { tool_call_id, .. } = message {
                    let call = self.running.iter().position(|c| c.id == *tool_call_id);
                    call.map(|i| self.running.remove(i));
                }
                self.print(&self.renderer.render_message(message));
            }
        }
    }

    /// Prints a complete message. The model is called again after the last
    /// tool result, so its time starts here.
    fn print(&mut self, rendered: &str) {
        self.progress = Progress::new();
        self.partial.clear();
        self.bar.suspend(|| print!("{rendered}"));
        self.update();
    }
}

impl Drop for StreamPrinter<'_> {
    fn drop(&mut self) {
        self.bar.finish_and_clear();
        print!("{}", self.partial);
    }
}
