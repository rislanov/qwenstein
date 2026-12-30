/// Replay the distinct rendered histories in the HTTP matrix. No server, disk
/// cache or state from a previous arm is available to either reference.
#[test]
#[ignore = "requires pinned GGUF and exclusive RTX Ada GPU for tool replay"]
fn tool_cache_replay() -> io::Result<()> {
    use crate::{chat_wire::ChatRequest, protocol::Tokenizer};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    // Full-vocabulary KL(matched || single prompt) in f64, without truncation.
    fn compare_row(a: &[u32], b: &[u32]) -> (f64, f64, bool) {
        let decode = |x: &u32| f64::from(f32::from_bits(*x));
        let normalize = |row: &[u32]| {
            let max = row.iter().map(decode).fold(f64::NEG_INFINITY, f64::max);
            let log_sum = row
                .iter()
                .map(|v| (decode(v) - max).exp())
                .sum::<f64>()
                .ln();
            max + log_sum
        };
        let top = |row: &[u32]| {
            row.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| decode(x).total_cmp(&decode(y)))
                .map(|(i, v)| (i, decode(v)))
                .unwrap()
        };
        assert_eq!(a.len(), b.len());
        let x = normalize(a);
        let y = normalize(b);
        let kl = a
            .iter()
            .zip(b)
            .map(|(u, v)| {
                let logp = decode(u) - x;
                logp.exp() * (logp - (decode(v) - y))
            })
            .sum::<f64>();
        assert!(kl.is_finite());
        let (i, first) = top(a);
        let second = a
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != i)
            .map(|(_, v)| decode(v))
            .fold(f64::NEG_INFINITY, f64::max);
        (kl, first - second, i == top(b).0)
    }

    let path = |key| std::path::PathBuf::from(std::env::var_os(key).expect(key));
    let mut model = Model::open(path("QWEN_SHARD1"), path("QWEN_SHARD2"))?;
    let tokenizer = Tokenizer::from_model(&mut model)?;
    let model = Arc::new(model);
    let weights = unsafe { model.map_weights()? };
    let render = |body: &Value| {
        let r = ChatRequest::parse(body, "qwen4-local").unwrap();
        let (ids, boundaries, _) = tokenizer
            .encode_chat_with_prefix(r.messages, r.tools, r.options, None, true)
            .unwrap();
        (ids, prompt_cache::cuts(boundaries))
    };
    let groups: Vec<Value> =
        serde_json::from_slice(include_bytes!("../../../tests/http/tool-replay.json"))?;
    let mut seen = std::collections::HashMap::new();
    for group in groups {
        let capacity = group["capacity"].as_u64().unwrap() as u32;
        let mut body = group["base"].clone();
        let system = &mut body["messages"][0]["content"];
        *system = json!(format!(
            "{}{}",
            system.as_str().unwrap(),
            " x".repeat(capacity as usize - 1024)
        ));
        let (base, _) = render(&body);
        let mut start = body.clone();
        start["messages"].as_array_mut().unwrap().truncate(2);
        let (prompt, cuts) = render(&start);
        let initial = prompt.len();
        let saved = group["saved"].as_u64().unwrap() as usize;
        assert_eq!(initial, group["initial"].as_u64().unwrap() as usize);
        assert!(base.starts_with(&prompt) && Tokenizer::is_chat_end(base[saved - 1]));
        for (case, variant) in group["variants"].as_object().unwrap() {
            let mut next = body.clone();
            let calls = next["messages"][2]["tool_calls"].as_array_mut().unwrap();
            if case == "swap" {
                calls.reverse();
            }
            let count = calls.len();
            assert_eq!(count, variant["args"].as_array().unwrap().len());
            for (i, call) in calls.iter_mut().enumerate() {
                call["function"]["arguments"] = variant["args"][i].clone();
            }
            let (ids, next_cuts) = render(&next);
            let b = variant["cached"].as_u64().unwrap() as usize;
            assert_eq!(ids.len(), variant["prompt"].as_u64().unwrap() as usize);
            let common = base[..saved]
                .iter()
                .zip(&ids)
                .take_while(|(x, y)| x == y)
                .count();
            assert!(b <= common && b < ids.len() && (b == initial || b == saved));
            let index = seen.len();
            let key = (capacity, initial, b, ids.clone());
            let witness = *seen.entry(key).or_insert(index);
            eprintln!(
                "tool_case {}",
                json!({"capacity":capacity,"case":case,"calls":count,
                "common":common,"saved":saved,"cached":b,"replayed":common-b,"novel":ids.len()-common,
                "old":(common<saved).then(||base[common]),"new":(common<saved).then(||ids[common]),"witness":witness})
            );
            if witness != index {
                continue;
            }
            let run = |arm: &str, forced: &[u32]| -> io::Result<_> {
                let mut session =
                    Session::load_exact_fitted_server(model.clone(), &weights, capacity)?;
                session.configure_prompt_cache(15usize << 30, true)?;
                session.with_active_workers(|s| {
                    assert_eq!(s.position(), 0);
                    let ctx = s.context.0.as_ptr();
                    let staging = prompt_cache::Staging::for_context(ctx, usize::MAX)?.unwrap();
                    let state = |s: &Session<'_>| -> io::Result<_> {
                        let generation = s.generation.as_ref().unwrap();
                        let mut history = Sha256::new();
                        staging.stream_history(ctx, true, s.position(), |bytes| {
                            history.update(bytes);
                            Ok(())
                        })?;
                        let mut raw = staging.save(ctx, s.position())?;
                        // QvDev through n_miss_token. Keep position, GDN oldest
                        // and both QSA arrays restored by k_restore_cursor.
                        let split = raw.len() - 58 * 4;
                        for word in [1, 2, 3, 4, 5, 36, 57] {
                            raw[split + word * 4..split + word * 4 + 4].fill(0);
                        }
                        let anchor = generation
                            .adapt
                            .as_ref()
                            .unwrap()
                            .cache_anchor(ctx)?
                            .encode();
                        Ok((
                            generation.tokens.clone(),
                            history.finalize(),
                            Sha256::digest(raw),
                            snapshot_counts(ctx)?,
                            s.adapt_journal(),
                            Sha256::digest(anchor),
                        ))
                    };
                    let mut first = if arm == "cold" {
                        s.prefill_http_prompt(&ids, false, false, next_cuts, || Ok(()))?
                    } else {
                        let mut predicted =
                            s.prefill_http_prompt(&prompt, false, false, cuts, || Ok(()))?;
                        if arm == "cached" || b == saved {
                            for &id in &base[initial..saved - 1] {
                                assert_eq!(predicted, id, "generated history");
                                predicted = s.step_greedy(id)?;
                            }
                            assert_eq!(predicted, base[saved - 1]);
                            s.ingest(predicted)?;
                        }
                        s.save_checkpoint()?;
                        if arm == "cached" {
                            s.publish_ram_answer(Some("tool"))?;
                            let restored =
                                match s.restore_ram_prompt(&ids, next_cuts, Some("tool"))? {
                                    Some((pos, canonical, _)) => {
                                        assert!(!canonical);
                                        Some(pos)
                                    }
                                    None => s.restore_prompt_checkpoint(&ids)?,
                                };
                            assert_eq!(restored, Some(b));
                        }
                        assert_eq!(s.generation()?.tokens, &ids[..b]);
                        s.prefill_http_prompt(&ids[b..], true, false, next_cuts, || Ok(()))?
                    };
                    assert_eq!(s.generation()?.tokens, ids);
                    let pre = state(s)?;
                    let mut predictions = vec![first];
                    let mut rows = Vec::new();
                    let mut routes = Vec::new();
                    // Enable only after prefill. A route log during prompt
                    // ingestion would replace the batched path with scalar steps.
                    let mut receipt = ptr::null();
                    status(
                        unsafe { ffi::qw_set_route_capture(ctx, 1, &mut receipt) },
                        "capture decode routes",
                    )?;
                    assert!(!receipt.is_null());
                    for i in 0..4 {
                        let input = forced.get(i).copied().unwrap_or(first);
                        let (id, row) = s.step_logits_and_id(input)?;
                        assert!(row.iter().all(|x| x.is_finite()));
                        rows.push(row.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                        // Each successful step fences writes to this session's
                        // mapped receipt. Copy it before the next step.
                        routes.push(unsafe { receipt.cast::<[u8; ROUTE_BYTES]>().read_volatile() });
                        predictions.push(id);
                        first = id;
                    }
                    s.save_checkpoint()?;
                    Ok((predictions, rows, pre, state(s)?, routes))
                })
            };
            let clean = run("matched", &[])?;
            let cached = run("cached", &clean.0)?;
            assert_eq!(clean.0, cached.0);
            assert!(clean.4 == cached.4, "decode routes");
            assert!(clean.1 == cached.1, "logits");
            for (a, b) in [(&clean.2, &cached.2), (&clean.3, &cached.3)] {
                assert!(a.0 == b.0, "committed IDs");
                assert_eq!(a.1, b.1, "KV");
                assert_eq!(a.2, b.2, "recurrent and cursor");
                assert!(a.3 == b.3, "route counts");
                assert_eq!(a.4, b.4, "journal");
                assert_eq!(a.5, b.5, "adaptive anchor");
            }
            let cold = run("cold", &clean.0)?;
            assert!(cold.2.0 == clean.2.0 && cold.3.0 == clean.3.0);
            let comparisons: Vec<_> = clean
                .1
                .iter()
                .zip(&cold.1)
                .map(|(a, b)| compare_row(a, b))
                .collect();
            let max_abs = clean
                .1
                .iter()
                .flatten()
                .zip(cold.1.iter().flatten())
                .map(|(&a, &b)| (f32::from_bits(a) - f32::from_bits(b)).abs())
                .fold(0f32, f32::max);
            eprintln!(
                "tool_match {}",
                json!({"witness":index,"cold_max_abs":max_abs,
                "cold_top1":cold.0==clean.0,"cold_rows":comparisons,"cold_routes":cold.4==clean.4,
                "cold_first":cold.0[0]==clean.0[0],"cold_prompt_kv":cold.2.1==clean.2.1,
                "cold_prompt_recurrent":cold.2.2==clean.2.2,"cold_prompt_counts":cold.2.3==clean.2.3,
                "cold_prompt_adapt":cold.2.4==clean.2.4 && cold.2.5==clean.2.5,"cold_kv":cold.3.1==clean.3.1,
                "cold_recurrent":cold.3.2==clean.3.2,"cold_counts":cold.3.3==clean.3.3,
                "cold_adapt":cold.3.4==clean.3.4 && cold.3.5==clean.3.5})
            );
        }
    }
    Ok(())
}
