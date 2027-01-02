use super::*;

const OPUS_56: &str = "claude-opus-5-6";
const OPUS_55: &str = "claude-opus-5-5";
const OPUS_5: &str = "claude-opus-5";
const OPUS_48: &str = "claude-opus-4-8";
const SONNET_56: &str = "claude-sonnet-5-6";
const SONNET_55: &str = "claude-sonnet-5-5";
const SONNET_5: &str = "claude-sonnet-5";
const CATEGORIES: [&str; 4] = ["bio", "cyber", "frontier_llm", "cryptanalysis"];
const FALLBACKS: [(ClaudeModel, [Option<&str>; 4]); 4] = [
    (
        ClaudeModel::Opus56,
        [Some(OPUS_5), Some(OPUS_48), Some(OPUS_55), Some(OPUS_55)],
    ),
    (
        ClaudeModel::Sonnet56,
        [
            Some(SONNET_55),
            Some(SONNET_5),
            Some(SONNET_5),
            Some(SONNET_55),
        ],
    ),
    (
        ClaudeModel::Opus55,
        [Some(OPUS_5), Some(OPUS_48), Some(OPUS_5), Some(OPUS_5)],
    ),
    (
        ClaudeModel::Sonnet55,
        [None, Some(SONNET_5), Some(SONNET_5), Some(SONNET_5)],
    ),
];
const ANSWER: &str = "<summary>answered</summary>";

struct Filtered {
    asked: Atom<Vec<String>>,
    refusing: Atom<Vec<(&'static str, &'static str)>>,
    summarizes: bool,
}

impl Filtered {
    fn new(summarizes: bool) -> Arc<Self> {
        Arc::new(Self {
            asked: Atom::new(Vec::new()),
            refusing: Atom::new(Vec::new()),
            summarizes,
        })
    }

    fn refuse(&self, models: &[&'static str]) {
        self.refusing
            .set(models.iter().map(|model| (*model, "bio")).collect());
    }

    fn expect(&self, label: &str, models: &[&str]) -> Result<(), String> {
        let asked = self.asked.update(std::mem::take);
        if asked == models {
            Ok(())
        } else {
            Err(format!("{label}: asked {asked:?}, expected {models:?}"))
        }
    }

    fn reply(&self, body: &Value) -> (StatusCode, String) {
        let model = body["model"].as_str().unwrap_or_default();
        self.asked.update(|asked| asked.push(model.to_owned()));
        let summary = body.get("compaction").is_some();
        if summary && !self.summarizes {
            let error = json!({"type":"error","error":{"type":"invalid_request_error","message":"compaction: Extra inputs are not permitted"}});
            return (StatusCode::BAD_REQUEST, error.to_string());
        }
        let refused = self.refusing.read(|refusing| {
            let refused = refusing.iter().find(|(refusing, _)| *refusing == model);
            refused.map(|(_, category)| *category)
        });
        let body = if let Some(category) = refused {
            refusal(model, category)
        } else if summary {
            let block = json!({"type":"compaction","content":ANSWER,"signature":"sig"});
            crate::server::events(model, "summary", &block, None, "compaction")
        } else {
            let block = json!({"type":"text","text":ANSWER});
            crate::server::events(model, "answer", &block, None, "end_turn")
        };
        (StatusCode::OK, body)
    }
}

fn refusal(model: &str, category: &str) -> String {
    [
        json!({"type":"message_start","message":{"id":"msg_refused","type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":0}}}),
        json!({"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","category":category,"explanation":"sim"}},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ]
    .iter()
    .map(|event| format!("data: {event}\n\n"))
    .collect()
}

struct FilteredWire(Arc<Filtered>);

impl ClaudeHttpTransport for FilteredWire {
    fn post(
        &self,
        request: ClaudeHttpRequest,
    ) -> ClaudeHttpFuture<'_, Result<ClaudeHttpResponse, ClaudeHttpError>> {
        Box::pin(async move {
            let body = serde_json::from_str(request.body.as_str()).unwrap_or_default();
            let (status, body) = self.0.reply(&body);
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

fn runtime(kv: &SimSql, wire: &Arc<Filtered>, model: ClaudeModel) -> Result<Nanocode, String> {
    let timeout = std::time::Duration::from_secs(30);
    let client = ClaudeClient::messages_api("http://filter.sim/v1", "sim", timeout, timeout)
        .map_err(|error| error.to_string())?
        .with_transport(FilteredWire(Arc::clone(wire)));
    Nanocode::builder()
        .durability(nanocode::session_store(kv.store()).map_err(|error| error.to_string())?)
        .runner_management(false)
        .workspace(std::env::temp_dir())
        .claude(nanocode::ClaudeHarness::new(client))
        .harness_model(model.into())
        .build()
        .map_err(|error| error.to_string())
}

async fn ask(agent: &Agent, prompt: &str) -> Result<(), String> {
    let result = agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|error| format!("{prompt}: {error}"))?
        .result()
        .await
        .map_err(|error| format!("{prompt}: {error}"))?;
    if result.final_message != ANSWER {
        return Err(format!(
            "{prompt}: unexpected reply {:?}",
            result.final_message
        ));
    }
    Ok(())
}

async fn check_turns(kv: SimSql) -> Result<(), String> {
    let wire = Filtered::new(true);
    for (model, fallbacks) in FALLBACKS {
        let runtime = runtime(&kv, &wire, model)?;
        for (category, fallback) in CATEGORIES.into_iter().zip(fallbacks) {
            let label = format!("{model} refused for {category}");
            wire.refusing.set(vec![(model.as_str(), category)]);
            let (agent, _) = runtime
                .spawn()
                .build()
                .await
                .map_err(|error| error.to_string())?;
            let answered = ask(&agent, "Look into this").await;
            match fallback {
                Some(fallback) => {
                    answered.map_err(|error| format!("{label}: {error}"))?;
                    wire.expect(&label, &[model.as_str(), fallback])?;
                }
                None if answered.is_ok() => return Err(format!("{label}: answered")),
                None => wire.expect(&label, &[model.as_str(); 3])?,
            }
        }
        runtime
            .shutdown()
            .await
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

async fn check_compaction(kv: SimSql, summarizes: bool) -> Result<(), String> {
    let wire = Filtered::new(summarizes);
    let runtime = runtime(&kv, &wire, ClaudeModel::Opus56)?;
    let (agent, _) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| error.to_string())?;
    ask(&agent, "Begin").await?;
    wire.expect("before the compaction", &[OPUS_56])?;
    wire.refuse(&[OPUS_56, OPUS_5]);
    if agent.compact().await.is_ok() {
        return Err("a compaction that every model refused succeeded".to_owned());
    }
    wire.expect(
        "a compaction refused by the fallback too",
        if summarizes {
            &[OPUS_56, OPUS_5]
        } else {
            &[OPUS_56, OPUS_56, OPUS_5]
        },
    )?;
    wire.refuse(&[OPUS_56]);
    agent
        .compact()
        .await
        .map_err(|error| format!("refused compaction: {error}"))?;
    wire.expect("a refused compaction", &[OPUS_56, OPUS_5])?;
    let aside = agent
        .side_question("What did they say?")
        .await
        .map_err(|error| format!("refused side question: {error}"))?;
    if aside.text() != ANSWER {
        return Err(format!("unexpected side answer {:?}", aside.text()));
    }
    wire.expect("a refused side question", &[OPUS_56, OPUS_5])?;
    wire.refusing
        .set(vec![(OPUS_56, "bio"), (OPUS_5, "cyber"), (OPUS_48, "bio")]);
    if agent.side_question("What did they say?").await.is_ok() {
        return Err("a side question that every model refused was answered".to_owned());
    }
    wire.expect("refused down to the last", &[OPUS_56, OPUS_5, OPUS_48])?;
    wire.refuse(&[]);
    ask(&agent, "Continue").await?;
    wire.expect("after the compaction", &[OPUS_56])?;
    runtime.shutdown().await.map_err(|error| error.to_string())
}

pub(super) fn verify(seed: u64, mutation: WireParityMutation) -> Result<(), String> {
    if mutation == WireParityMutation::ClaudeRefusalFallbackSkipped {
        claude_sim::mutate(claude_sim::Mutation::RefusalFallbackSkipped);
    }
    let checked = run_async(seed, "refused turns", check_turns)
        .and_then(|()| {
            run_async(seed, "refused summary by the API", |kv| {
                check_compaction(kv, true)
            })
        })
        .and_then(|()| {
            run_async(seed, "refused summary in words", |kv| {
                check_compaction(kv, false)
            })
        });
    claude_sim::mutate(claude_sim::Mutation::None);
    checked.map_err(|error| format!("refusal fallback: {error}"))
}
