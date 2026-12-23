//! Server-sent events: the payloads of `data:` lines.

use futures::{Stream, StreamExt, stream};

struct State<S> {
    bytes: S,
    buffer: Vec<u8>,
    done: bool,
}

/// Turns a byte stream into the payloads of its `data:` lines.
///
/// Lines may be split across byte chunks and end in `\n` or `\r\n`; a line is
/// only decoded once complete, so split UTF-8 characters are kept intact.
pub(crate) fn data<S, B, E>(bytes: S) -> impl Stream<Item = Result<String, E>>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
{
    let state = State {
        bytes,
        buffer: Vec::new(),
        done: false,
    };
    stream::unfold(state, |mut state| async move {
        loop {
            let line = match state.buffer.iter().position(|&b| b == b'\n') {
                Some(end) => {
                    let mut line: Vec<u8> = state.buffer.drain(..=end).collect();
                    line.pop();
                    line
                }
                None if state.done && !state.buffer.is_empty() => std::mem::take(&mut state.buffer),
                None if state.done => return None,
                None => {
                    match state.bytes.next().await {
                        Some(Ok(bytes)) => state.buffer.extend_from_slice(bytes.as_ref()),
                        Some(Err(e)) => return Some((Err(e), state)),
                        None => state.done = true,
                    }
                    continue;
                }
            };

            let line = String::from_utf8_lossy(&line);
            let line = line.strip_suffix('\r').unwrap_or(&line);
            if let Some(data) = line.strip_prefix("data:") {
                return Some((Ok(data.trim().to_owned()), state));
            }
        }
    })
}
