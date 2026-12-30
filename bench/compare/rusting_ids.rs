use rusting_strata::{chat::Template, gguf::Gguf, serve, tokenizer::Tokenizer};
use std::{env, fs, path::PathBuf};

fn main() -> anyhow::Result<()> {
    let model = Gguf::open(&PathBuf::from(env::var_os("QWEN_SHARD1").unwrap()))?;
    let tok = Tokenizer::from_gguf(&model)?;
    let dir = PathBuf::from(env::args_os().nth(1).unwrap());
    for cap in [4096, 131072, 262144] {
        for case in ["cold", "warm"] {
            let file = dir.join(format!("{cap}-{case}"));
            let req = serve::chat_request(&fs::read(file.with_extension("json"))?)?;
            let (template, think) = Template::detect(
                model
                    .meta
                    .get("tokenizer.chat_template")
                    .and_then(|v| v.as_str()),
            )
            .with_effort(req.reasoning_effort.as_deref(), req.think);
            let (_, prompt) = template.generation_prompt(
                None,
                &req.messages,
                &req.tools,
                think.unwrap(),
                req.preserve_thinking.unwrap_or(false),
            )?;
            let ids = tok.encode(&prompt)?;
            fs::write(
                file.with_extension("rustingstrata"),
                ids.into_iter()
                    .flat_map(|id| (id as u32).to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}
