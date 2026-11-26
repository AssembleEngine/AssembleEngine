//! The game owns the widget set and routes messages. Only a controller can
//! request asset loads, and each widget instance keeps private Wasm memory.

use super::{Source, Stamp, report};
use ae_ui::widget::{Compiled, Controller, Guest, Layout, Sandbox, validate_message};
use ae_ui_sdk::{Action, Command, Event, MAX_EVENTS, MAX_WIDGETS, Message};
use ae_view::ViewTable;
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, sync::Arc};

const MAX_CACHED_MODULES: usize = 16;
const MAX_PENDING_EVENTS: usize = MAX_WIDGETS * MAX_EVENTS + 32;
type View = Option<Arc<ViewTable>>;

#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Change {
    #[default]
    None,
    Model,
    Document,
}

pub(super) struct Session {
    controller: Option<Controller>,
    pub widgets: BTreeMap<u32, Widget>,
    events: Vec<Event>,
    cache: BTreeMap<String, (Option<Stamp>, Compiled)>,
}

pub(super) struct Widget {
    pub slot: usize,
    pub layout: Layout,
    guest: Guest,
    asset: Option<String>,
    stamp: Option<Stamp>,
    failed: bool,
}

impl Widget {
    fn new(
        sandbox: &Sandbox,
        module: &Compiled,
        slot: usize,
        asset: Option<String>,
        stamp: Option<Stamp>,
    ) -> Result<Self> {
        let (guest, layout) = sandbox.instantiate(module)?;
        Ok(Self {
            slot,
            layout,
            guest,
            asset,
            stamp,
            failed: false,
        })
    }
}

impl Session {
    pub fn new(sandbox: &Sandbox, source: &Source, module: &Compiled, view: View) -> Result<Self> {
        let mut session = Self {
            controller: None,
            widgets: BTreeMap::new(),
            events: Vec::new(),
            cache: BTreeMap::new(),
        };
        if source.is_controller() {
            let mut controller = sandbox.controller(module)?;
            let commands = controller.update(view.clone(), &[])?;
            session.controller = Some(controller);
            session.dispatch(sandbox, source, &view, commands, true);
        } else {
            let mut widget = Widget::new(sandbox, module, 0, None, None)?;
            let update = widget.guest.update(view, None, &[])?;
            widget.layout.apply(update.text)?;
            session.widgets.insert(1, widget);
        }
        Ok(session)
    }

    pub fn has_events(&self) -> bool {
        !self.events.is_empty()
    }

    pub fn button(&self, action: u64) -> Option<(u32, u32)> {
        let (id, button) = ((action >> 32) as u32, action as u32);
        self.widgets
            .get(&id)
            .filter(|widget| !widget.failed && widget.layout.is_button(button))
            .map(|_| (id, button))
    }

    pub fn step(
        &mut self,
        sandbox: &Sandbox,
        source: &Source,
        view: View,
        tick: bool,
        click: Option<(u32, u32)>,
    ) -> Change {
        let mut change = Change::None;
        if let Some((id, button)) = click {
            self.event(Event::Click { id, button });
            change = self.update_widget(id, &view, Some(button), &[]);
        }
        let events = std::mem::take(&mut self.events);
        let commands = if let Some(controller) = self.controller.as_mut() {
            match controller.update(view.clone(), &events) {
                Ok(commands) => commands,
                Err(error) => {
                    report("Game UI controller stopped", &error);
                    self.controller = None;
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        change.max(self.dispatch(sandbox, source, &view, commands, tick))
    }

    fn dispatch(
        &mut self,
        sandbox: &Sandbox,
        source: &Source,
        view: &View,
        commands: Vec<Command>,
        tick: bool,
    ) -> Change {
        let mut change = Change::None;
        let mut messages = BTreeMap::<u32, Vec<Message>>::new();
        for command in commands {
            let (id, action, result) = match command {
                Command::Load { id, path } => {
                    let result = self.load(sandbox, source, id, path).map(|()| {
                        messages.entry(id).or_default();
                        change = Change::Document;
                    });
                    (id, Action::Load, result)
                }
                Command::Unload { id } => {
                    let result = self.widgets.remove(&id).context("unknown widget ID").map(|_| {
                        messages.remove(&id);
                        self.events
                            .retain(|event| !matches!(event, Event::Loaded { id: loaded } if *loaded == id));
                        change = Change::Document;
                    });
                    (id, Action::Unload, result)
                }
                Command::Send { id, message } => {
                    let result = self
                        .widgets
                        .get(&id)
                        .filter(|widget| !widget.failed)
                        .context("widget is unavailable")
                        .and_then(|_| validate_message(&message))
                        .map(|()| messages.entry(id).or_default().push(message));
                    (id, Action::Send, result)
                }
            };
            if let Err(error) = result {
                report(&format!("UI controller {action:?} for widget {id} failed"), &error);
                self.event(Event::Failed { id, action });
            }
        }
        if tick {
            for &id in self.widgets.keys() {
                messages.entry(id).or_default();
            }
        }
        for (id, messages) in messages {
            change = change.max(self.update_widget(id, view, None, &messages));
        }
        change
    }

    fn load(&mut self, sandbox: &Sandbox, source: &Source, id: u32, path: String) -> Result<()> {
        ensure!(
            id != 0 && !self.widgets.contains_key(&id),
            "widget ID is zero or already loaded"
        );
        let slot = (0..MAX_WIDGETS)
            .find(|slot| !self.widgets.values().any(|widget| widget.slot == *slot))
            .context("too many active widgets")?;
        let asset = source.asset(&path)?;
        let stamp = asset.stamp();
        let module = self.compile(sandbox, &asset, &path, stamp)?;
        let widget = Widget::new(sandbox, &module, slot, Some(path), stamp)?;
        self.widgets.insert(id, widget);
        self.event(Event::Loaded { id });
        Ok(())
    }

    fn compile(&mut self, sandbox: &Sandbox, source: &Source, path: &str, stamp: Option<Stamp>) -> Result<Compiled> {
        if let Some((cached_stamp, module)) = self.cache.get(path)
            && *cached_stamp == stamp
        {
            return Ok(module.clone());
        }
        let module = source.compile(&sandbox.compiler())?;
        if self.cache.len() >= MAX_CACHED_MODULES
            && let Some(key) = self.cache.keys().next().cloned()
        {
            self.cache.remove(&key);
        }
        self.cache.insert(path.into(), (stamp, module.clone()));
        Ok(module)
    }

    pub fn reload_widgets(&mut self, sandbox: &Sandbox, source: &Source, view: &View) -> Change {
        let mut change = Change::None;
        for (id, path, slot, old_stamp) in self
            .widgets
            .iter()
            .filter_map(|(&id, widget)| Some((id, widget.asset.clone()?, widget.slot, widget.stamp)))
            .collect::<Vec<_>>()
        {
            let Ok(asset) = source.asset(&path) else { continue };
            let stamp = asset.stamp();
            if stamp == old_stamp {
                continue;
            }
            let result = self
                .compile(sandbox, &asset, &path, stamp)
                .and_then(|module| Widget::new(sandbox, &module, slot, Some(path), stamp))
                .and_then(|mut widget| {
                    let update = widget.guest.update(view.clone(), None, &[])?;
                    widget.layout.apply(update.text)?;
                    Ok((widget, update.events))
                });
            match result {
                Ok((widget, events)) => {
                    self.widgets.insert(id, widget);
                    self.event(Event::Loaded { id });
                    eprintln!("UI widget {id} reloaded");
                    for message in events {
                        self.event(Event::Message { id, message });
                    }
                    change = Change::Document;
                }
                Err(error) => {
                    self.widgets.get_mut(&id).unwrap().stamp = stamp;
                    report("UI widget reload rejected", &error);
                }
            }
        }
        change
    }

    fn event(&mut self, event: Event) {
        if self.controller.is_some() && self.events.len() < MAX_PENDING_EVENTS {
            self.events.push(event);
        }
    }

    fn update_widget(&mut self, id: u32, view: &View, click: Option<u32>, messages: &[Message]) -> Change {
        let Some(widget) = self.widgets.get_mut(&id).filter(|widget| !widget.failed) else {
            return Change::None;
        };
        let result = widget
            .guest
            .update(view.clone(), click, messages)
            .and_then(|update| Ok((widget.layout.apply(update.text)?, update.events)));
        match result {
            Ok((changed, events)) => {
                for message in events {
                    self.event(Event::Message { id, message });
                }
                if changed { Change::Model } else { Change::None }
            }
            Err(error) => {
                widget.failed = true;
                report(&format!("UI widget {id} stopped"), &error);
                self.event(Event::Failed {
                    id,
                    action: Action::Update,
                });
                Change::None
            }
        }
    }
}
