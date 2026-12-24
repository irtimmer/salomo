// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Letting the model call tools by writing Python.
//!
//! Inspired by Cloudflare's Code Mode and Anthropic's programmatic tool
//! calling. The code runs in [Monty](https://github.com/pydantic/monty), a
//! Python interpreter in isolated worker processes: it reaches the tools and a
//! few standard modules, but no files, network or environment.

mod sandbox;
mod stubs;
mod value;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use futures::FutureExt;
use futures::lock::Mutex;
use monty_pool::{Checkout, PoolError, ReplConfig, ResumeValue};
use monty_types::{ExcType, MontyException, TypeCheckingConfig, TypeCheckingFormat};
use salomo_core::{
    Error, Middleware, ModelNext, ModelRequest, Result, RunContext, ToolCallRequest, ToolNext,
    ToolResult,
};
use salomo_llm::{ChatCompletion, FunctionCall, FunctionType, Tool, ToolCall};
use serde_json::{Map, json};

pub use monty_pool::{Pool, PoolConfig};
pub use monty_types::ResourceLimits;

use sandbox::Stop;
use stubs::{Function, Stubs};

const TOOL_NAME: &str = "execute_python";

/// The modules of Monty that are of use without access to the system.
const MODULES: &str = "asyncio, collections, datetime, decimal, functools, itertools, json, math, \
re, statistics, typing";

/// Printing more than this, or four times the maximum output if that is more,
/// is not kept.
const MIN_PRINT_LIMIT: usize = 1024 * 1024;

/// Replaces the tools by a single one that runs Python code calling them.
///
/// In the code every tool is an async function. Intermediate results stay in
/// the sandbox instead of filling the context of the model, and one reply can
/// make many calls.
///
/// The calls made by the code go through the middlewares added after this one,
/// as if the model had made them, with the id `<id of the code call>/<n>`.
/// Middlewares added before this one see only the call with the code. So add
/// [`AutoMode`](crate::AutoMode) before it to judge whole scripts, or after it
/// to judge each call. A failed call raises a `RuntimeError` in the code, and a
/// refused one a `PermissionError`. An error of such a middleware ends the
/// script and the run.
///
/// The workers of the [`Pool`] are processes of the `monty` program, which is
/// installed separately, for example with `cargo install monty-runtime`.
pub struct CodeMode {
    pool: Arc<Pool>,
    tools: Option<HashSet<String>>,
    tool_name: String,
    type_check: bool,
    limits: ResourceLimits,
    max_output: usize,
    persist: bool,
}

/// The code tools last offered in a run, as a call only has the definition of
/// the tool. By name: an agent can have several of these middlewares.
#[derive(Default)]
struct CodeTools(std::sync::Mutex<HashMap<String, Arc<CodeTool>>>);

/// The sessions to continue in a conversation, by the name of the code tool.
///
/// One is taken out while it is used, so that it ends with its worker if the
/// run is cancelled.
#[derive(Default)]
struct Sessions(std::sync::Mutex<HashMap<String, Arc<Mutex<Option<Session>>>>>);

struct CodeTool {
    tools: Vec<Tool>,
    stubs: Stubs,
    tool: Tool,
}

struct Session {
    checkout: Checkout,
    /// The tools its code is checked against.
    code_tool: Arc<CodeTool>,
}

impl CodeMode {
    /// Offers all tools to the code. A pool can be shared by passing an `Arc`.
    pub fn new(pool: impl Into<Arc<Pool>>) -> Self {
        Self {
            pool: pool.into(),
            tools: None,
            tool_name: TOOL_NAME.to_owned(),
            type_check: true,
            limits: ResourceLimits {
                max_feed_duration: Some(Duration::from_secs(30)),
                max_memory: Some(256 * 1024 * 1024),
                max_total_sleep: Some(Duration::from_secs(60)),
                ..ResourceLimits::default()
            },
            max_output: 20_000,
            persist: false,
        }
    }

    /// Offers only the tools with these names to the code; the others stay
    /// available to the model as usual.
    pub fn only<N: Into<String>>(mut self, tools: impl IntoIterator<Item = N>) -> Self {
        self.tools = Some(tools.into_iter().map(Into::into).collect());
        self
    }

    /// The name of the tool running the code, `execute_python` by default.
    pub fn tool_name(mut self, name: impl Into<String>) -> Self {
        self.tool_name = name.into();
        self
    }

    /// Whether to check the code against the signatures of the tools before
    /// running it; on by default.
    pub fn type_check(mut self, type_check: bool) -> Self {
        self.type_check = type_check;
        self
    }

    /// The limits of a session. By default each script gets 30 seconds, not
    /// counting the time waiting for tools, and 256 MiB of memory.
    pub fn limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    /// The number of characters returned to the model, 20 000 by default.
    pub fn max_output(mut self, max_output: usize) -> Self {
        self.max_output = max_output;
        self
    }

    /// Keeps variables, functions and imports for the next scripts of the
    /// [`Conversation`](salomo_core::Conversation), which then run one at a
    /// time.
    ///
    /// Each conversation holds a worker from its first script until it is
    /// dropped. When all [`max_processes`](PoolConfig::max_processes) of the
    /// pool are held, a script in another conversation waits for one.
    pub fn persist(mut self, persist: bool) -> Self {
        self.persist = persist;
        self
    }

    /// The code tool for these tools, kept until the tools change.
    fn code_tool<C>(&self, ctx: &RunContext<'_, C>, tools: Vec<Tool>) -> Arc<CodeTool> {
        let code_tools = ctx.state.get_or_default::<CodeTools>();
        let mut code_tools = lock(&code_tools.0);
        match code_tools.get(&self.tool_name) {
            Some(code_tool) if code_tool.tools == tools => code_tool.clone(),
            _ => {
                let stubs = Stubs::new(&tools);
                let description = describe(&stubs, self.persist);
                let code = json!({ "type": "string", "description": "The Python code to run" });
                let parameters = Map::from_iter([
                    ("type".to_owned(), json!("object")),
                    ("properties".to_owned(), json!({ "code": code })),
                    ("required".to_owned(), json!(["code"])),
                ]);
                let tool = Tool::new(&self.tool_name, Some(description), parameters);
                let code_tool = Arc::new(CodeTool { tools, stubs, tool });
                code_tools.insert(self.tool_name.clone(), code_tool.clone());
                code_tool
            }
        }
    }

    /// Runs the code in a session of its own or, when persisting, in the one
    /// of the previous script.
    async fn run<C: Sync>(
        &self,
        code: String,
        code_tool: &Arc<CodeTool>,
        request: ToolCallRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ToolNext<'_, C>,
    ) -> Result<ToolResult> {
        if !self.persist {
            let mut checkout = self.checkout(code_tool).await?;
            let response = self
                .execute(&mut checkout, code, code_tool, request, ctx, next)
                .await?;
            // The response is complete, even if the worker cannot be reused
            let _ = checkout.finish().await;
            return Ok(response);
        }

        let sessions = ctx.conversation_state.get_or_default::<Sessions>();
        let session = lock(&sessions.0)
            .entry(self.tool_name.clone())
            .or_default()
            .clone();
        let mut kept = session.lock().await;
        // Other signatures cannot be checked together with the old code
        let session = kept
            .take()
            .filter(|session| session.code_tool.tools == code_tool.tools);
        let mut session = match session {
            Some(session) => session,
            None => Session {
                checkout: self.checkout(code_tool).await?,
                code_tool: code_tool.clone(),
            },
        };
        let response = self
            .execute(&mut session.checkout, code, code_tool, request, ctx, next)
            .await?;
        if session.checkout.worker_id().is_some() {
            *kept = Some(session);
            Ok(response)
        } else {
            let note = "\n(the sandbox was restarted: earlier variables are gone)";
            Ok(response.map(|text| text + note))
        }
    }

    async fn checkout(&self, code_tool: &CodeTool) -> Result<Checkout> {
        let config = ReplConfig {
            script_name: "main.py".to_owned(),
            limits: Some(self.limits.clone()),
            type_check: self.type_check,
            type_check_stubs: self.type_check.then(|| code_tool.stubs.file()),
            type_check_config: TypeCheckingConfig {
                format: TypeCheckingFormat::Concise,
                color: false,
            },
            ..ReplConfig::default()
        };
        self.pool.checkout(&config).await.map_err(fatal)
    }

    async fn execute<C: Sync>(
        &self,
        checkout: &mut Checkout,
        code: String,
        code_tool: &CodeTool,
        request: ToolCallRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ToolNext<'_, C>,
    ) -> Result<ToolResult> {
        let functions = &code_tool.stubs.functions;
        let next = &next;
        let mut count = 0;
        let mut call: Box<sandbox::Call> = Box::new(|function, arguments| {
            count += 1;
            let call = ToolCall {
                id: format!("{}/{count}", request.call.id),
                r#type: FunctionType::Function,
                function: FunctionCall {
                    name: function.tool.function.name.clone(),
                    arguments,
                },
                extra_content: None,
            };
            let tool = Some(&function.tool);
            async move {
                let request = ToolCallRequest {
                    call: &call,
                    tool,
                    messages: request.messages,
                };
                Ok(match next.run(request, ctx).await? {
                    ToolResult::Success(text) => ResumeValue::Return(function.result(&text)),
                    ToolResult::Failed(error) => {
                        ResumeValue::Error(MontyException::runtime_error(error))
                    }
                    ToolResult::Refused(reason) => ResumeValue::Error(MontyException::new(
                        ExcType::PermissionError,
                        Some(reason),
                    )),
                })
            }
            .boxed()
        });

        let limit = MIN_PRINT_LIMIT.max(self.max_output.saturating_mul(4));
        let (output, result) =
            sandbox::run(checkout, code, &code_tool.stubs, limit, &mut *call).await;

        let result = match result {
            Ok(value) if value.type_name() == "NoneType" => Ok(None),
            Ok(value) => Ok(Some(format!(
                "Result:\n{}",
                value::render(value.as_ref(), limit)
            ))),
            Err(Stop::Agent(error)) => return Err(error),
            Err(Stop::Script(error @ (PoolError::Configuration(_) | PoolError::Spawn(_)))) => {
                return Err(fatal(error));
            }
            Err(Stop::Script(error)) => Err(explain(&error, functions)),
        };

        let output = output.trim_end();
        let output = (!output.is_empty()).then(|| format!("Output:\n{output}"));
        let join = |parts: [Option<String>; 2]| {
            let parts: Vec<_> = parts.into_iter().flatten().collect();
            truncate(parts.join("\n\n"), self.max_output)
        };
        Ok(match result {
            Ok(None) if output.is_none() => ToolResult::Success(
                "The code ran without output: end it with an expression or print() to see results."
                    .to_owned(),
            ),
            Ok(value) => ToolResult::Success(join([output, value])),
            // The error first, so that a lot of output does not cut it off
            Err(error) => ToolResult::Failed(join([Some(error), output])),
        })
    }
}

#[async_trait]
impl<C: Sync> Middleware<C> for CodeMode {
    async fn wrap_model(
        &self,
        mut request: ModelRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ModelNext<'_, C>,
    ) -> Result<ChatCompletion> {
        let in_code = |tool: &Tool| {
            let names = self.tools.as_ref();
            names.is_none_or(|names| names.contains(&tool.function.name))
        };
        let (selected, mut tools): (Vec<_>, Vec<_>) =
            request.tools.iter().cloned().partition(in_code);
        if tools.iter().any(|t| t.function.name == self.tool_name) {
            let message = format!("tool name {:?} is already in use", self.tool_name);
            return Err(Error::Middleware(message.into()));
        }

        tools.push(self.code_tool(ctx, selected).tool.clone());
        request.tools = tools.into();
        next.run(request, ctx).await
    }

    async fn wrap_tool_call(
        &self,
        request: ToolCallRequest<'_>,
        ctx: &RunContext<'_, C>,
        next: ToolNext<'_, C>,
    ) -> Result<ToolResult> {
        let function = &request.call.function;
        if function.name != self.tool_name {
            return next.run(request, ctx).await;
        }
        let code_tools = ctx.state.get_or_default::<CodeTools>();
        let code_tool = lock(&code_tools.0).get(&self.tool_name).cloned();
        let Some(code_tool) = code_tool else {
            return next.run(request, ctx).await;
        };

        let arguments = match function.parse_arguments() {
            Ok(arguments) => arguments,
            Err(e) => {
                return Ok(ToolResult::Failed(format!(
                    "arguments are not valid JSON: {e}"
                )));
            }
        };
        match arguments["code"].as_str().map(strip_fences) {
            Some(code) if !code.trim().is_empty() => {
                self.run(code.to_owned(), &code_tool, request, ctx, next)
                    .await
            }
            _ => Ok(ToolResult::Failed(
                "pass the Python code to run as the 'code' argument".to_owned(),
            )),
        }
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Problems with the pool itself, which the model cannot do anything about.
fn fatal(error: PoolError) -> Error {
    Error::Middleware(error.into())
}

/// Describes the failure of a script to the model, with the names of the tools
/// if it used one that does not exist.
fn explain(error: &PoolError, functions: &[Function]) -> String {
    let (text, unknown_name) = match error {
        PoolError::Typing(errors) => (
            format!("type check failed, the code did not run:\n{errors}"),
            errors.contains("unresolved-reference"),
        ),
        PoolError::Runtime(e) => (error.to_string(), e.exc_type() == ExcType::NameError),
        _ => (error.to_string(), false),
    };
    let text = text.trim_end();
    if !unknown_name {
        return text.to_owned();
    }
    let names: Vec<_> = functions.iter().map(|f| f.name.as_str()).collect();
    let names = match names.as_slice() {
        [] => "none".to_owned(),
        names => names.join(", "),
    };
    format!("{text}\n(the only tool functions are: {names})")
}

/// Removes the Markdown code fence the model may have put around the code.
fn strip_fences(code: &str) -> &str {
    let fenced = code
        .trim()
        .strip_prefix("```")
        .and_then(|code| code.strip_suffix("```"))
        .and_then(|code| code.split_once('\n'));
    fenced.map_or(code, |(_language, code)| code)
}

fn truncate(mut text: String, max: usize) -> String {
    if let Some((end, _)) = text.char_indices().nth(max) {
        let removed = text[end..].chars().count();
        text.truncate(end);
        text += &format!("\n... [truncated {removed} characters, return less output]");
    }
    text
}

fn describe(stubs: &Stubs, persist: bool) -> String {
    let state = if persist {
        "Variables, functions and imports from earlier runs persist: reuse them instead of \
         fetching or computing them again."
    } else {
        "Each run starts fresh: variables do not persist between runs."
    };
    if stubs.functions.is_empty() {
        let state = if persist {
            format!(" {state}")
        } else {
            String::new()
        };
        return format!(
            "\
Run Python code in a restricted sandbox, e.g. for calculations or text processing.
- Write a script; the value of the last expression is returned, `print()` output as well.
- There is no file system, network, environment, subprocess or package access. Only these \
modules can be imported: {MODULES}.{state}"
        );
    }

    let stubs = stubs.declarations();
    format!(
        "\
Run Python code that calls the tools below as async functions. Use it to chain tool calls, \
to run independent calls concurrently with asyncio.gather, and to filter, aggregate or \
transform tool results before you see them. Only what the code prints or returns comes \
back to you, so return just the information you need.

Each run of this tool is a full round trip to you, while the tool calls inside a script \
are cheap and can run concurrently. So do as much as you can in one script: gather what \
your next decision could need, and only run another script when the next step depends on \
what this one shows you.

How the code runs:
- Write a script, not a function: statements run top to bottom and `await` works at the \
top level. Every tool function is async, so always `await` it.
- The value of the last expression is returned, like in a notebook cell; `print()` output \
is returned as well. {state}
- Tool results have the declared type. Those of type `Any` are parsed from JSON when \
possible (dict, list, ...), otherwise they are returned as a string. A failing tool call raises an exception that you can catch.
- The code is type checked against the signatures below before it runs; if the check \
fails, nothing runs and you get the errors.
- The sandbox is a restricted Python interpreter: there is no file system, network, \
environment, subprocess or package access. Only these modules can be imported: {MODULES}. \
Builtins, str methods, f-strings, comprehensions, functions and classes work as usual.

Example:
```python
import asyncio
a, b = await asyncio.gather(tool_a(x=1), tool_b(x=2))
[item[\"name\"] for item in a if item[\"id\"] in b]
```

Available tool functions:
```python
{stubs}
```"
    )
}
