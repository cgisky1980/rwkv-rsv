//! JEV 0.1B hidden 提取器：给 CUA-RSI 的 `cua-rsi jev decide` 提供 768 维 mean-hidden。
//!
//! 提示词必须与 CUA-RSI `lib/jev.cjs` 的 `buildPrompt()`（以及 Ai00-X 的 JEV 训练口径）
//! 一致：`System: ...\n\nUser: <text>\n\nAssistant: {"label": "`；由调用方直接传入完整 prompt
//! 作为 argv[1]（或 stdin），本示例只负责分词、前向与 mean-pool。
//!
//! 用法：
//!   MODEL_PATH=.ai00-x-dev/models/rwkv/router-0.1B-int8.st \
//!   VOCAB_JSON=.ai00-x-dev/models/rwkv/vocab.json \
//!   cargo run --release --example jev_hidden -- "<prompt>"
//! 或：echo "<prompt>" | cargo run --release --example jev_hidden
//!
//! 输出一行 JSON：`{"hidden":[...768 f32...],"tokens":N}`。

use std::error::Error;
use std::io::Read;

use rwkv_rsv::gpu_model::{Bundle, ModelBuilder};
use rwkv_rsv::tokenizer::Tokenizer;

const HIDDEN_DIM: usize = 768;
const MAX_TOKENS_DEFAULT: usize = 512;

fn read_prompt() -> Result<String, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.is_empty() {
        return Ok(args.join(" "));
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    Ok(input.trim_end_matches(['\r', '\n']).to_string())
}

fn main() -> Result<(), Box<dyn Error>> {
    let prompt = read_prompt()?;
    if prompt.trim().is_empty() {
        return Err("missing prompt: pass it as argv[1] or stdin".into());
    }
    let model_path =
        std::env::var("MODEL_PATH").unwrap_or_else(|_| "router-0.1B-int8.st".to_string());
    let vocab_path = std::env::var("VOCAB_JSON").unwrap_or_else(|_| "vocab.json".to_string());
    let max_tokens: usize = std::env::var("MAX_TOKENS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(MAX_TOKENS_DEFAULT);

    let vocab = std::fs::read_to_string(&vocab_path)
        .map_err(|error| format!("cannot read vocab {vocab_path}: {error}"))?;
    let tokenizer =
        Tokenizer::new(&vocab).map_err(|error| format!("invalid vocab {vocab_path}: {error}"))?;
    let Bundle { mut model, .. } = ModelBuilder::new(model_path.clone())
        .build()
        .map_err(|error| format!("cannot load model {model_path}: {error}"))?;
    let dim = model.info().num_emb;
    if dim != HIDDEN_DIM {
        return Err(format!("model hidden dim {dim}, expected {HIDDEN_DIM}").into());
    }
    let mut state = model
        .create_state()
        .map_err(|error| format!("cannot create state: {error}"))?;
    let mut tokens = tokenizer
        .encode(prompt.as_bytes())
        .map_err(|error| format!("tokenize failed: {error}"))?;
    tokens.truncate(max_tokens.max(1));
    if tokens.is_empty() {
        tokens.push(0);
    }
    model
        .reset_state_of(&state)
        .map_err(|error| format!("state reset failed: {error}"))?;
    let hidden = model
        .forward_seq_mean_hidden(&mut state, &tokens)
        .map_err(|error| format!("mean-hidden failed: {error}"))?;
    if hidden.len() != HIDDEN_DIM || !hidden.iter().all(|value| value.is_finite()) {
        return Err(format!("invalid hidden vector (dim {})", hidden.len()).into());
    }
    let payload = serde_json::json!({ "hidden": hidden, "tokens": tokens.len() });
    println!("{}", serde_json::to_string(&payload)?);
    Ok(())
}
