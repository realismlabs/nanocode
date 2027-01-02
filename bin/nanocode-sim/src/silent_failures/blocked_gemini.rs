use super::*;

const NUDGE: &str = "Error: A response attempt was blocked by content safety filters\nPlease provide a response that complies with content policies, or briefly explain to the user why you cannot help with this request";

fn blocks() -> Vec<Value> {
    let call = json!({"functionCall": {"name": "inspect_media", "args": {}}});
    let text = json!({"text": "half an answer"});
    let prompt = json!({
        "promptFeedback": {"blockReason": "OTHER"},
        "usageMetadata": {"promptTokenCount": 1, "totalTokenCount": 1}
    });
    [
        ("SAFETY", vec![text.clone()]),
        ("RECITATION", vec![text]),
        ("PROHIBITED_CONTENT", vec![call]),
        ("BLOCKLIST", Vec::new()),
        ("SPII", Vec::new()),
    ]
    .into_iter()
    .map(|(reason, parts)| finish_chunk(parts, Some(reason)))
    .chain([prompt])
    .collect()
}

async fn opened(kv: &SimSql, sender: &Arc<ScriptedSender>) -> Result<(Nanocode, Agent), String> {
    let runtime = build_agy_runtime(kv, Arc::clone(sender) as Arc<dyn Sender>, true)?;
    let (agent, _) = runtime
        .spawn()
        .build()
        .await
        .map_err(|error| error.to_string())?;
    Ok((runtime, agent))
}

async fn ask(agent: &Agent, prompt: &str) -> Result<String, String> {
    let turn = agent
        .prompt(PromptRequest::new(prompt))
        .await
        .map_err(|error| error.to_string())?;
    let result = turn.result().await.map_err(|error| error.to_string())?;
    Ok(result.final_message)
}

fn nudged(sender: &ScriptedSender, nudges: usize) -> Result<(), String> {
    let bodies = sender.bodies.update(std::mem::take);
    let (first, retries) = bodies.split_first().ok_or("no request")?;
    if retries.len() != nudges {
        return Err(format!("asked {} times again, not {nudges}", retries.len()));
    }
    let mut expected = first["contents"].clone();
    for retry in retries {
        let contents = expected.as_array_mut().ok_or("missing contents")?;
        contents.push(json!({"role": "user", "parts": [{"text": NUDGE}]}));
        if retry["contents"] != expected {
            return Err(format!("a retry sent {}", retry["contents"]));
        }
    }
    Ok(())
}

async fn check_turns(kv: SimSql) -> Result<(), String> {
    for block in blocks() {
        let chunks = vec![block.clone(), block.clone(), stop_chunk("answered")];
        let sender = ScriptedSender::new(chunks);
        let (_runtime, agent) = opened(&kv, &sender).await?;
        let said = ask(&agent, "answer").await;
        if said.as_deref() != Ok("answered") {
            return Err(format!("{block}: the turn ended with {said:?}"));
        }
        nudged(&sender, 2).map_err(|error| format!("{block}: {error}"))?;
        ask(&agent, "go on").await?;
        let next = sender.bodies.update(std::mem::take);
        if next.iter().any(|body| body.to_string().contains("safety")) {
            return Err(format!("{block}: the history keeps the block"));
        }
        sender.chunks.set(vec![block.clone(); 6].into());
        match ask(&agent, "answer").await {
            Err(error) if error.contains("Gemini blocked the request") => {}
            ended => return Err(format!("{block}: always blocked, ended with {ended:?}")),
        }
        nudged(&sender, 4).map_err(|error| format!("{block}: always blocked, {error}"))?;
    }
    Ok(())
}

async fn check_extras(kv: SimSql) -> Result<(), String> {
    for block in blocks() {
        let sender = ScriptedSender::new(vec![stop_chunk("answered")]);
        let (_runtime, agent) = opened(&kv, &sender).await?;
        ask(&agent, "answer").await?;
        for extra in ["side question", "compaction"] {
            sender.bodies.set(Vec::new());
            sender
                .chunks
                .set(vec![block.clone(), stop_chunk("plum")].into());
            let ended = match extra {
                "compaction" => agent.compact().await.map(drop),
                _ => agent.side_question("Which fruit?").await.map(drop),
            };
            ended.map_err(|error| format!("{extra}, {block}: {error}"))?;
            let bodies = sender.bodies.get();
            if bodies.len() != 2 || bodies[0]["contents"] != bodies[1]["contents"] {
                return Err(format!("{extra}, {block}: not asked again as it was"));
            }
        }
    }
    Ok(())
}

pub(super) fn verify(seed: u64, mutation: WireParityMutation) -> Result<(), String> {
    if mutation == WireParityMutation::AntigravityBlockedRecoverySkipped {
        sim::mutate(sim::Mutation::BlockedRecoverySkipped);
    }
    let checked = run_async(seed, "blocked turns", check_turns)
        .and_then(|()| run_async(seed, "blocked extras", check_extras));
    sim::mutate(sim::Mutation::None);
    checked.map_err(|error| format!("blocked by Gemini: {error}"))
}
