use super::{refusal_fallback::within, *};
use nanocode_backend_codex::{durability::CodexExtract, sim as codex_sim};

const HELD: &str = "the tool ran to its end";
const CODE: &str = "text(await tools.hold({}))";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lab {
    Opus,
    Haiku,
    Codex,
}

impl Lab {
    fn told(self, text: &str) -> String {
        match self {
            Self::Opus => format!("system {text}"),
            Self::Haiku | Self::Codex => self.told_between(text),
        }
    }

    fn told_between(self, text: &str) -> String {
        match self {
            Self::Opus | Self::Haiku => {
                format!("user <system-reminder>\n{text}\n</system-reminder>")
            }
            Self::Codex => format!("developer {text}"),
        }
    }

    fn step(self) -> [String; 2] {
        match self {
            Self::Opus | Self::Haiku => ["assistant", "user"],
            Self::Codex => ["custom_tool_call", "custom_tool_call_output"],
        }
        .map(str::to_owned)
    }
}

#[derive(Clone, Copy)]
enum Step {
    Call(&'static [&'static str]),
    Answer(&'static [&'static str]),
    Hang,
}

#[derive(Default)]
struct Host {
    agent: Atom<Option<Agent>>,
    steps: Atom<VecDeque<Step>>,
    during_call: Atom<&'static [&'static str]>,
    asked: Atom<Vec<Vec<Value>>>,
    last: Atom<Vec<Value>>,
}

impl Host {
    async fn append(&self, notes: &[&str]) -> Result<(), String> {
        let agent = Option::clone(&self.agent.get()).ok_or("no agent")?;
        for note in notes {
            agent
                .append_developer_message(*note)
                .await
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    async fn calls(&self, body: &[u8]) -> Result<bool, String> {
        let body: Value = serde_json::from_slice(body).map_err(|error| error.to_string())?;
        let messages = body.get("messages").or_else(|| body.get("input"));
        let mut messages = messages
            .and_then(Value::as_array)
            .cloned()
            .ok_or("a request without messages")?;
        messages.iter_mut().for_each(comparable);
        self.asked.update(|asked| asked.push(messages.clone()));
        match self.steps.update(VecDeque::pop_front) {
            Some(Step::Call(notes)) => {
                self.during_call.set(notes);
                Ok(true)
            }
            Some(Step::Answer(notes)) => self.append(notes).await.map(|()| false),
            Some(Step::Hang) => std::future::pending().await,
            None => Err("a request more than expected".to_owned()),
        }
    }

    fn expect(&self, label: &str, added: &[Vec<String>]) -> Result<(), String> {
        let asked = self.asked.update(std::mem::take);
        if asked.len() != added.len() {
            return Err(format!(
                "{label}: {} requests, expected {}",
                asked.len(),
                added.len()
            ));
        }
        for (messages, added) in asked.into_iter().zip(added) {
            let before = self.last.get();
            let new = messages
                .strip_prefix(before.as_slice())
                .ok_or_else(|| format!("{label}: a request changed what was sent before"))?;
            let new: Vec<String> = new.iter().map(said).collect();
            if !before.is_empty() && new != *added {
                return Err(format!("{label}: added {new:?}, expected {added:?}"));
            }
            self.last.set(messages);
        }
        Ok(())
    }

    async fn ask(&self, prompt: &str, steps: &[Step], added: &[Vec<String>]) -> Result<(), String> {
        let agent = Option::clone(&self.agent.get()).ok_or("no agent")?;
        self.steps.set(steps.iter().copied().collect());
        agent
            .prompt(PromptRequest::new(prompt).request_id(prompt))
            .await
            .map_err(|error| format!("{prompt}: {error}"))?
            .result()
            .await
            .map_err(|error| format!("{prompt}: {error}"))?;
        self.expect(prompt, added)
    }
}

fn comparable(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.remove("id");
            fields.remove("cache_control");
            fields.values_mut().for_each(comparable);
        }
        Value::Array(items) => items.iter_mut().for_each(comparable),
        _ => {}
    }
}

fn said(message: &Value) -> String {
    let role = message["role"]
        .as_str()
        .or_else(|| message["type"].as_str());
    let text = message["content"][0]["text"].as_str();
    role.into_iter().chain(text).collect::<Vec<_>>().join(" ")
}

struct Held(Arc<Host>);

impl nanocode::FunctionHandler for Held {
    fn call<'a>(
        &'a self,
        _name: &'a str,
        _input: Value,
        _context: ToolContext<'a>,
    ) -> nanocode::HostFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let notes = *self.0.during_call.get();
            self.0.append(notes).await?;
            nanocode_platform::sleep(std::time::Duration::from_secs(5)).await;
            Ok(HELD.into())
        })
    }
}

struct Wire(Arc<Host>);

impl ClaudeHttpTransport for Wire {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let (status, body) = match self.0.calls(request.body.as_bytes()).await {
                Ok(calls) => {
                    let id = format!("step{}", self.0.steps.get().len());
                    let (block, stop) = if calls {
                        let id = format!("toolu_{id}");
                        let input = json!({"code":CODE});
                        (
                            json!({"type":"tool_use","id":id,"name":"exec","input":input}),
                            "tool_use",
                        )
                    } else {
                        (json!({"type":"text","text":"done"}), "end_turn")
                    };
                    let body = crate::server::events("claude", &id, &block, None, stop);
                    (StatusCode::OK, body)
                }
                Err(error) => {
                    let error = json!({"type":"invalid_request_error","message":error});
                    (
                        StatusCode::BAD_REQUEST,
                        json!({"type":"error","error":error}).to_string(),
                    )
                }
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

impl nanocode::http::Layer for Wire {
    fn send<'a>(
        &'a self,
        request: Request,
        _next: nanocode::http::Next<'a>,
    ) -> BoxFuture<'a, Result<Response, HttpError>> {
        Box::pin(async move {
            let body = request.body.collect().await?;
            let calls = self.0.calls(&body).await.map_err(HttpError::new)?;
            let item = if calls {
                let id = format!("call_{}", self.0.steps.get().len());
                json!({"type":"custom_tool_call","call_id":id,"name":"exec","input":CODE})
            } else {
                let text = json!([{"type":"output_text","text":"done"}]);
                json!({"type":"message","role":"assistant","content":text})
            };
            let usage = json!({"input_tokens":1,"output_tokens":1,"total_tokens":2});
            let body: String = [
                json!({"type":"response.created","response":{"id":"resp_step"}}),
                json!({"type":"response.output_item.done","output_index":0,"item":item}),
                json!({"type":"response.completed","response":{"id":"resp_step","status":"completed","usage":usage}}),
            ]
            .iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect();
            Ok(Response::new(
                StatusCode::OK,
                event_stream(),
                Box::pin(nanocode_sync::stream::once(
                    async move { Ok(body.into_bytes()) },
                )),
            ))
        })
    }
}

enum Store {
    Rows(SimSql),
    Gates(Arc<MemoryGates>),
}

async fn opened(
    store: &Store,
    host: &Arc<Host>,
    lab: Lab,
    session: Option<&str>,
) -> Result<(Nanocode, Agent), String> {
    let builder = match store {
        Store::Rows(kv) => Nanocode::builder()
            .durability(nanocode::session_store(kv.store()).map_err(|error| error.to_string())?),
        Store::Gates(gates) => {
            let facts = nanocode_gates::GateFacts::new(GateConfig {
                store: Arc::clone(gates) as SharedGates,
                policy: Policy {
                    codec: Codec::Plain,
                    at_risk: Default::default(),
                    seen: Window::Turns(8),
                    thinking: ThinkingRetention::Session,
                },
                extract: match lab {
                    Lab::Codex => Arc::new(CodexExtract::new(false, Vec::new())),
                    Lab::Opus | Lab::Haiku => {
                        Arc::new(nanocode::claude::durability::ClaudeExtract::new(Vec::new()))
                    }
                },
                tools: Arc::new(NoGateTools),
                workspace: None,
            });
            Nanocode::builder().gates(Arc::new(facts.pin_model_boundaries()))
        }
    };
    let held = Arc::clone(host);
    let builder = builder
        .tools_factory(move |_| {
            let handler = Arc::new(Held(Arc::clone(&held)));
            let schema = json!({"type": "object", "properties": {}});
            nanocode::Tools::builder()
                .without_defaults()
                .tool(nanocode::FunctionTool::new(
                    "hold",
                    "Take some seconds",
                    schema,
                    handler,
                ))
                .build()
        })
        .runner_management(false)
        .workspace(std::env::temp_dir());
    let runtime = match lab {
        Lab::Codex => {
            let openai = nanocode::OpenAi::builder("sim")
                .api_base_url("http://notes.sim/v1")
                .transport(nanocode::codex::transport::ResponsesTransport::Https)
                .http_layer(Wire(Arc::clone(host)))
                .store(false)
                .build()
                .map_err(|error| error.to_string())?;
            builder
                .openai(nanocode::CodexHarness::new(openai).direct_tools_for(|_| false))
                .harness_model(ModelSelection::Codex(CodexModel::Luna))
        }
        Lab::Opus | Lab::Haiku => {
            let timeout = std::time::Duration::from_secs(30);
            let client = ClaudeClient::messages_api("http://notes.sim/v1", "sim", timeout, timeout)
                .map_err(|error| error.to_string())?
                .with_transport(Wire(Arc::clone(host)));
            let model = if lab == Lab::Opus {
                ClaudeModel::Opus56
            } else {
                ClaudeModel::Haiku45
            };
            builder
                .claude(nanocode::ClaudeHarness::new(client).direct_tools_for(|_| false))
                .harness_model(model.into())
        }
    }
    .build()
    .map_err(|error| error.to_string())?;
    let (agent, _) = match session {
        Some(session) => runtime.open_session(session).await,
        None => runtime.spawn().build().await,
    }
    .map_err(|error| error.to_string())?;
    host.agent.set(Some(agent.clone()));
    Ok((runtime, agent))
}

fn after_answer(notes: &[String], prompt: &str) -> Vec<String> {
    let mut added = vec!["assistant done".to_owned()];
    added.extend_from_slice(notes);
    added.push(format!("user {prompt}"));
    added
}

fn after_call(lab: Lab, notes: &[&str]) -> Vec<String> {
    let told = notes.iter().map(|note| lab.told(note));
    lab.step().into_iter().chain(told).collect()
}

async fn check_turns(store: &Store, lab: Lab) -> Result<(), String> {
    let host = Arc::new(Host::default());
    let (runtime, agent) = opened(store, &host, lab, None).await?;
    let steps = [
        Step::Call(&["one", "two"]),
        Step::Call(&[]),
        Step::Answer(&[]),
    ];
    let added = [
        Vec::new(),
        after_call(lab, &["one", "two"]),
        after_call(lab, &[]),
    ];
    host.ask("Begin", &steps, &added).await?;
    let ran = json!(*host.last.get()).to_string().matches(HELD).count();
    if ran != 2 {
        return Err(format!("{ran} of 2 tools ran to their end"));
    }
    let added = [after_answer(&[], "Go on")];
    host.ask("Go on", &[Step::Answer(&["three"])], &added)
        .await?;
    let added = [after_answer(&[lab.told_between("three")], "And on")];
    host.ask("And on", &[Step::Answer(&[])], &added).await?;
    host.append(&["four"]).await?;
    let added = [after_answer(&[lab.told_between("four")], "And so on")];
    host.ask("And so on", &[Step::Answer(&[])], &added).await?;
    runtime
        .shutdown()
        .await
        .map_err(|error| error.to_string())?;
    let (runtime, _) = opened(store, &host, lab, Some(agent.session_id())).await?;
    let added = [after_answer(&[], "Reopened")];
    host.ask("Reopened", &[Step::Answer(&[])], &added).await?;
    runtime.shutdown().await.map_err(|error| error.to_string())
}

fn check_interrupted(seed: u64, clock: &Arc<Clock>, store: &Store, lab: Lab) -> Result<(), String> {
    let host = Arc::new(Host::default());
    let session = Atom::new(String::new());
    let interrupted = within(seed, clock, "interrupted", async {
        let (_runtime, agent) = opened(store, &host, lab, None).await?;
        session.set(agent.session_id().to_owned());
        let steps = [Step::Call(&["one"]), Step::Hang];
        host.ask("Begin", &steps, &[]).await
    })?;
    if interrupted.is_some() {
        return Err("the turn ended before the interruption".to_owned());
    }
    host.expect("interrupted", &[Vec::new(), after_call(lab, &["one"])])?;
    within(seed, clock, "resumed", async {
        host.steps.set(VecDeque::from([Step::Answer(&[])]));
        let (runtime, agent) = opened(store, &host, lab, Some(&session.get())).await?;
        agent
            .resume_interrupted_turns()
            .await
            .map_err(|error| error.to_string())?;
        agent.requests_settled().await;
        host.expect("resumed", &[Vec::new()])?;
        let added = [after_answer(&[], "Go on")];
        host.ask("Go on", &[Step::Answer(&[])], &added).await?;
        runtime.shutdown().await.map_err(|error| error.to_string())
    })?
    .ok_or_else(|| "the resumed turn did not end".to_owned())
}

fn check(seed: u64, gates: bool, lab: Lab) -> Result<(), String> {
    let clock = Clock::new();
    let store = || match gates {
        true => Store::Gates(Arc::new(MemoryGates::new())),
        false => Store::Rows(SimSql::open(seed, &clock)),
    };
    within(
        seed,
        &clock,
        "developer messages",
        check_turns(&store(), lab),
    )?
    .ok_or_else(|| "a turn did not end".to_owned())?;
    check_interrupted(seed, &clock, &store(), lab)
}

pub(super) fn verify(seed: u64, mutation: WireParityMutation) -> Result<(), String> {
    match mutation {
        WireParityMutation::ClaudeDeveloperMessageWaitsTurn => {
            claude_sim::mutate(claude_sim::Mutation::DeveloperMessageWaitsTurn);
        }
        WireParityMutation::CodexDeveloperMessageWaitsTurn => {
            codex_sim::mutate(codex_sim::Mutation::DeveloperMessageWaitsTurn);
        }
        _ => {}
    }
    let checked = [Lab::Opus, Lab::Haiku, Lab::Codex]
        .into_iter()
        .flat_map(|lab| [(lab, "rows", false), (lab, "gates", true)])
        .try_for_each(|(lab, name, gates)| {
            check(seed, gates, lab)
                .map_err(|error| format!("developer messages, {lab:?} over {name}: {error}"))
        });
    claude_sim::mutate(claude_sim::Mutation::None);
    codex_sim::mutate(codex_sim::Mutation::None);
    checked
}
