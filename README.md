# Salomo

Simple and small agentic AI framework, written in Rust.

## Chat

```sh
export LLAMA_BASE_URL=http://localhost:8080/v1
cargo run -p salomo-cli -- -m llamacpp/<model>
```

Models are named `<provider>/<model>`, with `openai`, `llamacpp` or `gemini` as provider.
Set `OPENAI_API_KEY` or `GEMINI_API_KEY` to use those.
A `.env` file is read as well.

## Library

```rust
use salomo_core::{Agent, toolify};
use salomo_llm::{ChatModel, Message, ProviderKind};
use schemars::JsonSchema;
use serde::Deserialize;

/// Add two numbers.
#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let provider = ProviderKind::LlamaCpp.provider_from_env()?;
    let agent = Agent::builder(ChatModel::new(provider, "<model>"))
        .tool(toolify("add", |args: Add, _: &()| async move { Ok(args.a + args.b) }))
        .build()
        .await?;

    let mut messages = vec![Message::user("What is 1234 + 5678?")].into();
    let response = agent.invoke(&mut messages, &()).await?;
    println!("{}", response.output);
    Ok(())
}
```

## Crates

- `salomo-llm`: access to LLMs
- `salomo-core`: agents and tools
- `salomo-middleware`: ready-made middlewares for agents
- `salomo-cli`: terminal chat

## License

Copyright (c) 2026 Iwan Timmer

Licensed under the [MPL-2.0](LICENSE).
