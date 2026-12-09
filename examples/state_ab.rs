//! zero / mode / wrong-mode 成对离线评测（阶段 2 与阶段 3/6 的评分底座）。
//!
//! 输入 JSONL（每行）：`{"id": "...", "prompt": "...", "max_tokens": 64?}`
//! 环境变量：
//! - `MODEL_PATH` / `VOCAB_JSON`（必填）；
//! - `STATES_DIR` 模式 state 目录（`<mode>.safetensors`）；
//! - `ARMS` 逗号分隔的臂：`zero` 或 `<标签>:<mode>`，默认 `zero`；
//! - `OUT` 输出 NDJSON；`MAX_TOKENS` 全局默认（默认 64）；
//! - `VOCAB_SHA256` / `BASE_MODEL_SHA256`（可选）跳过重新计算。
//!
//! 输出每行：
//! `{"row_id","arm","mode","state_sha256","text","token_ids","first_token","prefill_ms","decode_ms"}`
//!
//! 用法：
//! ```powershell
//! $env:DATA="...\dev.jsonl"; $env:OUT="...\ab.ndjson"; $env:STATES_DIR="...\states"
//! $env:ARMS="zero,dispatch:dispatch,wrong:delegate"
//! cargo run --release --example state_ab
//! ```

use std::error::Error;
use std::io::{BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rwkv_rsv::gpu_model::{Bundle, ModelBuilder, State};
use rwkv_rsv::state_io::{self, ModeState, ModelDims};
use rwkv_rsv::tokenizer::Tokenizer;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Row {
    id: String,
    prompt: String,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct OutRow {
    row_id: String,
    arm: String,
    mode: Option<String>,
    state_sha256: Option<String>,
    text: String,
    token_ids: Vec<u32>,
    first_token: Option<u32>,
    prefill_ms: u64,
    decode_ms: u64,
}

struct Arm {
    label: String,
    mode: Option<String>,
    state: State,
    flat: Option<Vec<f32>>,
    sha256: Option<String>,
}

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn eos_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    let mut ids = Vec::new();
    for marker in ["<|end|>", "<|endoftext|>"] {
        if let Ok(encoded) = tokenizer.encode(marker.as_bytes())
            && encoded.len() == 1
            && !ids.contains(&encoded[0])
        {
            ids.push(encoded[0]);
        }
    }
    ids
}

fn parse_arms(raw: &str) -> Vec<(String, Option<String>)> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|spec| match spec.split_once(':') {
            Some((label, mode)) => (label.to_string(), Some(mode.to_string())),
            None if spec == "zero" => ("zero".to_string(), None),
            None => (spec.to_string(), Some(spec.to_string())),
        })
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let data_path = std::env::var("DATA")?;
    let out_path = std::env::var("OUT")?;
    let model_path = std::env::var("MODEL_PATH")?;
    let vocab_path = std::env::var("VOCAB_JSON")?;
    let states_dir = std::env::var("STATES_DIR").ok().map(PathBuf::from);
    let arms_spec = std::env::var("ARMS").unwrap_or_else(|_| "zero".to_string());
    let global_max: usize = std::env::var("MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);

    let Bundle { mut model, .. } = ModelBuilder::new(&model_path).build()?;
    let info = model.info();
    let dims = ModelDims {
        n_layer: info.num_layer,
        n_embd: info.num_emb,
        n_head: info.num_head,
        head_size: info.head_size,
    };
    let vocab_text = std::fs::read_to_string(&vocab_path)?;
    let tokenizer = Tokenizer::new(&vocab_text)?;
    let stop_ids = eos_ids(&tokenizer);
    // 与桌面本地路径同口径的停止串（ChatML 角色块边界）。
    let stop_strings: Vec<String> = std::env::var("STOP")
        .unwrap_or_else(|_| {
            "\n\nUser:,\n\nSystem:,\n\nAssistant:,\n\nInstruction:,\n\nInput:".to_string()
        })
        .split(',')
        .map(|s| s.replace("\\n", "\n"))
        .collect();

    let vocab_sha = match std::env::var("VOCAB_SHA256") {
        Ok(v) => v,
        Err(_) => state_io::sha256_file(Path::new(&vocab_path))?,
    };
    let base_sha = match std::env::var("BASE_MODEL_SHA256") {
        Ok(v) => v,
        Err(_) => state_io::sha256_file(Path::new(&model_path))?,
    };

    let mut arms: Vec<Arm> = Vec::new();
    for (label, mode) in parse_arms(&arms_spec) {
        let state = model.create_state()?;
        let (flat, sha) = match &mode {
            None => (None, None),
            Some(mode) => {
                let dir = states_dir
                    .as_ref()
                    .ok_or("ARMS 含模式臂时必须设置 STATES_DIR")?;
                let path = dir.join(format!("{mode}.safetensors"));
                let loaded: ModeState =
                    state_io::load_mode_state(&path, mode, dims, &vocab_sha, &base_sha)?;
                (Some(loaded.flat), Some(loaded.sha256))
            }
        };
        arms.push(Arm {
            label,
            mode,
            state,
            flat,
            sha256: sha,
        });
    }

    let mut writer = BufWriter::new(std::fs::File::create(&out_path)?);
    let mut processed = 0usize;
    for line in std::io::BufReader::new(std::fs::File::open(&data_path)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let row: Row = serde_json::from_str(&line)?;
        let tokens = tokenizer.encode(row.prompt.as_bytes())?;
        if tokens.is_empty() {
            return Err(format!("row {} prompt 分词为空", row.id).into());
        }
        let max_tokens = row.max_tokens.unwrap_or(global_max).max(1);
        for arm in arms.iter_mut() {
            let started = Instant::now();
            match &arm.flat {
                Some(flat) => model.state_load(&arm.state, flat)?,
                None => model.reset_state_of(&arm.state)?,
            }
            // 初始态必须复位 v_first 快照标志（快照态语义见 `State::reset_v_first_flag`）。
            arm.state.reset_v_first_flag();
            let mut logits = model.forward_seq_with_state(&mut arm.state, &tokens)?;
            let prefill_ms = started.elapsed().as_millis() as u64;
            let decode_started = Instant::now();
            let mut picked: Vec<u32> = Vec::with_capacity(max_tokens);
            let mut text = String::new();
            for _ in 0..max_tokens {
                let token = argmax(&logits);
                if stop_ids.contains(&token) {
                    break;
                }
                picked.push(token);
                text = String::from_utf8_lossy(&tokenizer.decode(&picked)?).into_owned();
                if let Some(pos) = stop_strings
                    .iter()
                    .filter_map(|stop| text.find(stop.as_str()))
                    .min()
                {
                    text.truncate(pos);
                    break;
                }
                logits = model.forward_with_state(&mut arm.state, &[token])?;
            }
            let decode_ms = decode_started.elapsed().as_millis() as u64;
            serde_json::to_writer(
                &mut writer,
                &OutRow {
                    row_id: row.id.clone(),
                    arm: arm.label.clone(),
                    mode: arm.mode.clone(),
                    state_sha256: arm.sha256.clone(),
                    text,
                    token_ids: picked.clone(),
                    first_token: picked.first().copied(),
                    prefill_ms,
                    decode_ms,
                },
            )?;
            writer.write_all(b"\n")?;
        }
        processed += 1;
        if processed.is_multiple_of(20) {
            writer.flush().ok();
            println!("progress: {processed}");
        }
    }
    writer.flush()?;
    println!("done: {processed} rows x {} arms -> {out_path}", arms.len());
    Ok(())
}
