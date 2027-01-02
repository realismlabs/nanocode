use super::*;

const NOTICE: &str = "One of your commands was slow.";
const RUNNING: &str = "Script running with cell ID ";

type Step = (&'static str, Value, bool);

fn bash(seconds: u64, told: bool) -> Step {
    ("Bash", json!({"seconds": seconds}), told)
}

fn background(seconds: u64) -> Step {
    (
        "Bash",
        json!({"seconds": seconds, "run_in_background": true}),
        false,
    )
}

fn delegate(seconds: u64) -> Step {
    ("Delegate", json!({"seconds": seconds}), false)
}

fn cell(code: &str, told: bool) -> Step {
    (
        "exec",
        json!({"code": code, "yield_time_ms": 120_000}),
        told,
    )
}

fn yielded(code: &str) -> Step {
    ("exec", json!({"code": code, "yield_time_ms": 5_000}), false)
}

fn wait(seconds: u64, told: bool) -> Step {
    ("wait", json!({"yield_time_ms": seconds * 1_000}), told)
}

struct Sleeper(&'static str);

impl Tool for Sleeper {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(self.0, "Take some seconds", json!({"type": "object"}))
    }

    fn execute<'life0, 'life1, 'async_trait>(
        &'life0 self,
        input: ToolInput,
        _context: ToolContext<'life1>,
    ) -> Pin<Box<dyn Future<Output = ToolResult> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(async move {
            let input: Value = input.decode_json()?;
            let seconds = input["seconds"].as_u64().unwrap_or_default();
            nanocode_platform::sleep(std::time::Duration::from_secs(seconds)).await;
            Ok(ToolOutput::text("done"))
        })
    }
}

#[derive(Default)]
struct Scripted {
    steps: Atom<VecDeque<Step>>,
    told: Atom<Vec<bool>>,
}

impl Scripted {
    fn reply(&self, body: &Value) -> Result<String, String> {
        let model = body["model"].as_str().unwrap_or_default();
        let messages = body["messages"]
            .as_array()
            .ok_or("a request without messages")?;
        let told = match messages.as_slice() {
            [.., before, last] if last["role"] == "system" && last.to_string().contains(NOTICE) => {
                before.to_string().contains("tool_result")
            }
            _ => false,
        };
        self.told.update(|all| all.push(told));
        let Some((name, mut input, _)) = self.steps.update(VecDeque::pop_front) else {
            let block = json!({"type":"text","text":"done"});
            return Ok(crate::server::events(
                model, "answer", &block, None, "end_turn",
            ));
        };
        if name == "wait" {
            let text = body["messages"].to_string();
            let (_, cell) = text.rsplit_once(RUNNING).ok_or("no cell is running")?;
            input["cell_id"] = cell
                .split(|character: char| !character.is_ascii_alphanumeric())
                .next()
                .into();
        }
        let id = format!("step{}", messages.len());
        let block = json!({"type":"tool_use","id":format!("toolu_{id}"),"name":name,"input":{}});
        let delta = json!({"type":"input_json_delta","partial_json":input.to_string()});
        Ok(crate::server::events(
            model,
            &id,
            &block,
            Some(delta),
            "tool_use",
        ))
    }
}

struct ScriptedWire(Arc<Scripted>);

impl ClaudeHttpTransport for ScriptedWire {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let body = serde_json::from_str(request.body.as_str()).unwrap_or_default();
            let (status, body) = match self.0.reply(&body) {
                Ok(body) => (StatusCode::OK, body),
                Err(error) => (
                    StatusCode::BAD_REQUEST,
                    json!({"type":"error","error":{"type":"invalid_request_error","message":error}})
                        .to_string(),
                ),
            };
            Ok(ClaudeHttpResponse::new(
                status,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

async fn check(
    agent: &Agent,
    wire: &Scripted,
    label: &str,
    steps: impl IntoIterator<Item = Step>,
) -> Result<(), String> {
    let steps: VecDeque<Step> = steps.into_iter().collect();
    let expected: Vec<bool> = std::iter::once(false)
        .chain(steps.iter().map(|(_, _, told)| *told))
        .collect();
    wire.steps.set(steps);
    wire.told.set(Vec::new());
    agent
        .prompt(PromptRequest::new(label))
        .await
        .map_err(|error| format!("{label}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{label}: {error}"))?;
    let told = wire.told.get();
    if *told != expected {
        return Err(format!("{label}: told {told:?}, expected {expected:?}"));
    }
    Ok(())
}

async fn opened(
    kv: &SimSql,
    wire: &Arc<Scripted>,
    model: ClaudeModel,
    direct: bool,
    note: bool,
) -> Result<(Nanocode, Agent), String> {
    let timeout = std::time::Duration::from_secs(30);
    let client = ClaudeClient::messages_api("http://slow.sim/v1", "sim", timeout, timeout)
        .map_err(|error| error.to_string())?
        .with_transport(ScriptedWire(Arc::clone(wire)));
    let runtime = Nanocode::builder()
        .tools_factory(|_| {
            nanocode::Tools::builder()
                .without_defaults()
                .tool(Sleeper("Bash"))
                .tool(Sleeper("Delegate"))
                .build()
        })
        .durability(nanocode::session_store(kv.store()).map_err(|error| error.to_string())?)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .claude(
            nanocode::ClaudeHarness::new(client)
                .direct_tools_for(move |_| direct)
                .configure(move |builder| Ok(builder.slow_command_note(note))),
        )
        .harness_model(model.into())
        .build()
        .map_err(|error| error.to_string())?;
    let (agent, _) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| error.to_string())?;
    Ok((runtime, agent))
}

async fn check_steps(kv: SimSql) -> Result<(), String> {
    let wire = Arc::new(Scripted::default());
    let (_runtime, agent) = opened(&kv, &wire, ClaudeModel::Opus56, true, true).await?;
    let steps = [
        background(20),
        delegate(20),
        bash(10, false),
        bash(16, true),
        bash(16, false),
        bash(16, false),
        bash(16, false),
        bash(16, true),
    ];
    check(&agent, &wire, "direct tools", steps).await?;
    check(&agent, &wire, "a new prompt", [bash(16, true)]).await?;
    let (_runtime, agent) = opened(&kv, &wire, ClaudeModel::Opus56, false, true).await?;
    let steps = [
        cell(
            "await tools.Bash({seconds: 20, run_in_background: true})",
            false,
        ),
        cell("await tools.Delegate({seconds: 20})", false),
        cell(
            "await tools.Bash({seconds: 8}); await tools.Bash({seconds: 8})",
            true,
        ),
        yielded("await tools.Bash({seconds: 100})"),
        wait(70, true),
        wait(70, false),
        cell("await tools.Delegate({seconds: 70})", false),
        cell("await tools.Bash({seconds: 16})", true),
    ];
    check(&agent, &wire, "Code Mode", steps).await
}

async fn check_untold(kv: SimSql) -> Result<(), String> {
    let wire = Arc::new(Scripted::default());
    let (_runtime, agent) = opened(&kv, &wire, ClaudeModel::Opus56, true, true).await?;
    check(&agent, &wire, "the main agent", [bash(16, true)]).await?;
    let (fork, _) = agent
        .fork(ForkRequest::latest())
        .await
        .map_err(|error| error.to_string())?;
    check(&fork, &wire, "a fork", [bash(16, true)]).await?;
    let (subagent, _) = agent
        .spawn_with(SpawnOptions::new())
        .await
        .map_err(|error| error.to_string())?;
    check(&subagent, &wire, "a subagent", [bash(16, false)]).await?;
    let (_runtime, other) = opened(&kv, &wire, ClaudeModel::Opus55, true, true).await?;
    check(&other, &wire, "another model", [bash(16, false)]).await?;
    let (_runtime, silent) = opened(&kv, &wire, ClaudeModel::Opus56, true, false).await?;
    check(&silent, &wire, "turned off", [bash(16, false)]).await
}

pub(super) fn verify(seed: u64, mutation: WireParityMutation) -> Result<(), String> {
    if mutation == WireParityMutation::ClaudeSlowCommandNoteSkipped {
        claude_sim::mutate(claude_sim::Mutation::SlowCommandNoteSkipped);
    }
    let checked = run_async(seed, "slow steps", check_steps)
        .and_then(|()| run_async(seed, "slow steps elsewhere", check_untold));
    claude_sim::mutate(claude_sim::Mutation::None);
    checked.map_err(|error| format!("slow command: {error}"))
}
