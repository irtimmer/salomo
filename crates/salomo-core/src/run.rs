// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The data of a run of an agent and of its conversation.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use salomo_llm::{Message, Messages};

/// A conversation with an agent, continued by every run on it.
///
/// Create one from its messages: `Conversation::from(vec![Message::user("Hi")])`.
#[derive(Debug, Default)]
pub struct Conversation {
    pub messages: Messages,
    /// Data of the middlewares, see [`RunContext::conversation_state`].
    pub state: State,
}

impl From<Vec<Message>> for Conversation {
    fn from(messages: Vec<Message>) -> Self {
        Self {
            messages: messages.into_iter().collect(),
            state: State::default(),
        }
    }
}

/// The run a [`Middleware`](crate::Middleware) is called for.
#[derive(Debug)]
pub struct RunContext<'a, C = ()> {
    /// The context passed to [`Agent::invoke`](crate::Agent::invoke), as the
    /// tools get it.
    pub context: &'a C,
    /// Different for every run, also those of other processes.
    pub run_id: &'a str,
    /// The number of the model call, from 1, that is made or whose tools are
    /// called; 0 before the first.
    pub step: usize,
    /// Data of the middlewares, dropped when the run ends.
    pub state: &'a State,
    /// Data of the middlewares, kept for the next runs of the conversation.
    /// Unlike the messages, it is not restored when a run fails.
    pub conversation_state: &'a State,
}

/// Holds one value of every type.
///
/// Use a private type to keep a value to yourself. Tools can run at the same
/// time, so values are shared: one that changes needs a lock or atomics.
///
/// ```
/// use std::sync::atomic::{AtomicUsize, Ordering};
///
/// #[derive(Default)]
/// struct Calls(AtomicUsize);
///
/// let state = salomo_core::State::default();
/// state.get_or_default::<Calls>().0.fetch_add(1, Ordering::Relaxed);
/// ```
#[derive(Debug, Default)]
pub struct State(Mutex<HashMap<TypeId, Value>>);

type Value = Arc<dyn Any + Send + Sync>;

impl State {
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.lock().get(&TypeId::of::<T>()).cloned().map(downcast)
    }

    /// The value of this type, stored first if there is none.
    pub fn get_or_default<T: Default + Send + Sync + 'static>(&self) -> Arc<T> {
        let mut values = self.lock();
        let value = values
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Arc::new(T::default()));
        downcast(value.clone())
    }

    /// Stores a value, returning the one it replaces.
    pub fn insert<T: Send + Sync + 'static>(&self, value: T) -> Option<Arc<T>> {
        let old = self.lock().insert(TypeId::of::<T>(), Arc::new(value));
        old.map(downcast)
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<TypeId, Value>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn downcast<T: Send + Sync + 'static>(value: Value) -> Arc<T> {
    value.downcast().expect("stored under its own type")
}
