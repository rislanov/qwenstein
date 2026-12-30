use qwenstein::{chat_wire::ChatRequest, gguf::Model, protocol::Tokenizer};
use std::{env, fs, io, path::PathBuf};

fn main() -> io::Result<()> {
    let mut model = Model::open(
        env::var_os("QWEN_SHARD1").unwrap(),
        env::var_os("QWEN_SHARD2").unwrap(),
    )?;
    let tok = Tokenizer::from_model(&mut model)?;
    let dir = PathBuf::from(env::args_os().nth(1).unwrap());
    for cap in [4096, 131072, 262144] {
        for case in ["cold", "warm"] {
            let file = dir.join(format!("{cap}-{case}"));
            let body = serde_json::from_slice(&fs::read(file.with_extension("json"))?)?;
            let r = ChatRequest::parse(&body, "qwen4-local")?;
            let ids = tok.encode_chat(r.messages, r.tools, r.options)?;
            fs::write(
                file.with_extension("qwenstein"),
                ids.into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
            )?;
        }
    }
    Ok(())
}
