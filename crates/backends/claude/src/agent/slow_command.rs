use super::*;

const NOTICE: &str = include_str!("../../prompts/slow_command.md");
const SLOW: Duration = Duration::from_secs(15);
const PAUSE: Duration = Duration::from_secs(60);

#[derive(Clone, Default)]
pub(super) struct Commands {
    running: nanocode_sync::Set<Arc<str>>,
    ran: bool,
}

impl Commands {
    pub(super) fn started(&mut self, call_id: &str, tool: &str, input: Option<&Value>) {
        let background = input
            .and_then(|input| input.get("run_in_background"))
            .and_then(Value::as_bool)
            .unwrap_or_default();
        if tool == "Bash" && !background {
            self.running.insert(Arc::from(call_id));
            self.ran = true;
        }
    }

    pub(super) fn ended(&mut self, call_id: &str) {
        self.running.remove(call_id);
    }

    pub(super) fn end_step(&mut self) -> bool {
        let running = !self.running.is_empty();
        std::mem::replace(&mut self.ran, running)
    }
}

impl State {
    pub(super) fn slow_command_notice(
        &self,
        model: &str,
        answered: Instant,
        told: &mut Option<Instant>,
    ) -> Option<String> {
        let due = self.slow_command_note
            && self.lineage.origin != Origin::Subagent
            && model
                .parse::<nanocode_agent_core::ClaudeModel>()
                .is_ok_and(|model| model == nanocode_agent_core::ClaudeModel::Opus56)
            && nanocode_platform::elapsed(answered) >= SLOW
            && told.is_none_or(|told| nanocode_platform::elapsed(told) >= PAUSE)
            && !crate::sim::mutated(crate::sim::Mutation::SlowCommandNoteSkipped);
        due.then(|| {
            *told = Some(nanocode_platform::now());
            NOTICE.trim_end().to_owned()
        })
    }
}
