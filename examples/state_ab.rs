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
    /// 首 token 时延：状态装载 + prefill + 首步采样（含 state 装载开销）。
    ttft_ms: u64,
    decode_ms: u64,
    /// 宿主式修复轮（首轮解析失败后带校验错误重发一次）的输出。
    #[serde(skip_serializing_if = "Option::is_none")]
    repaired_text: Option<String>,
    /// 停止原因：eos（token 0 或单 token 标记）/ stop（ChatML 边界串）/ max。
    stop_reason: String,
    /// 触发停止的 token（stop 串命中时为该步采样 token）。
    stop_token: Option<u32>,
    /// 生成 token 数（含触发 EOS 的 0，不含 stop 串命中后的截断步）。
    generated_tokens: usize,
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

/// 首个括号配平且 JSON 解析通过的对象结束字节位（与桌面 `rwkv_llm.rs` 同口径）。
fn first_json_object_end(text: &str) -> Option<usize> {
    let mut search = 0;
    while let Some(rel) = text[search..].find('{') {
        let start = search + rel;
        let mut depth = 0usize;
        let mut in_string = false;
        let mut escaped = false;
        for (offset, ch) in text[start..].char_indices() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        let end = start + offset + ch.len_utf8();
                        if serde_json::from_str::<serde_json::Value>(&text[start..end]).is_ok() {
                            return Some(end);
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
        search = start + 1;
    }
    None
}

fn eos_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    // token 0 是训练器词表的 `<EOD>`（vocab.json 从 1 开始，0 位为空字节），
    // 采样命中即文档结束；与桌面 `rwkv_llm.rs` 的 EOS 口径保持一致。
    let mut ids = vec![0u32];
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

/// 与宿主 `parseDecision` 同口径的围栏清理（`^\`\`\`(?:json)?\s*|\s*\`\`\`$`）。
fn strip_fences(text: &str) -> String {
    let mut value = text.trim();
    if let Some(rest) = value.strip_prefix("```") {
        let rest = rest.strip_prefix("json").unwrap_or(rest);
        value = rest.trim_start();
    }
    if let Some(rest) = value.strip_suffix("```") {
        value = rest.trim_end();
    }
    value.to_string()
}

/// 宿主修复轮 prompt：system 追加固定提示，user 换成 `{input, validationError}`。
fn build_repair_prompt(prompt: &str, error: &str) -> Option<String> {
    let user_marker = "\n\nUser: ";
    let assistant_marker = "\n\nAssistant: ";
    let user_pos = prompt.find(user_marker)?;
    let assistant_pos = prompt.rfind(assistant_marker)?;
    if assistant_pos <= user_pos {
        return None;
    }
    let system = prompt.get("System: ".len()..user_pos)?;
    let user_text = &prompt[user_pos + user_marker.len()..assistant_pos];
    let input: serde_json::Value = serde_json::from_str(user_text).ok()?;
    let payload = serde_json::json!({
        "input": input,
        "validationError": error,
    });
    Some(format!(
        "System: {system}\n上一次输出未通过校验。根据原始请求重新生成一条符合契约的调度结果。\n\nUser: {}\n\nAssistant: ",
        serde_json::to_string(&payload).ok()?
    ))
}

/// 一条贪心解码结果（首次/修复轮共用）。
struct Decoded {
    text: String,
    picked: Vec<u32>,
    prefill_ms: u64,
    ttft_ms: u64,
    decode_ms: u64,
    stop_reason: &'static str,
    stop_token: Option<u32>,
}

/// 复位到该臂的起步态后贪心解码一条。
#[allow(clippy::too_many_arguments)]
fn reset_and_decode(
    model: &mut rwkv_rsv::gpu_model::GpuModel,
    arm: &mut Arm,
    tokenizer: &Tokenizer,
    tokens: &[u32],
    max_tokens: usize,
    stop_ids: &[u32],
    stop_strings: &[String],
    json_stop: bool,
    fence_stop: bool,
) -> Result<Decoded, Box<dyn Error>> {
    let started = Instant::now();
    match &arm.flat {
        Some(flat) => model.state_load(&arm.state, flat)?,
        None => model.reset_state_of(&arm.state)?,
    }
    // 初始态必须复位 v_first 快照标志（快照态语义见 `State::reset_v_first_flag`）。
    arm.state.reset_v_first_flag();
    // 与桌面 `PREFILL_CHUNK` 对齐：可选分块 prefill（`PREFILL_CHUNK=768`），
    // 避免离线单次前向与产品分块前向的数值差异影响 checkpoint 选择。
    let chunk: usize = std::env::var("PREFILL_CHUNK")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);
    let mut logits = if chunk > 0 && tokens.len() > chunk {
        let mut out = Vec::new();
        for part in tokens.chunks(chunk) {
            out = model.forward_seq_with_state(&mut arm.state, part)?;
        }
        out
    } else {
        model.forward_seq_with_state(&mut arm.state, tokens)?
    };
    let prefill_ms = started.elapsed().as_millis() as u64;
    let decode_started = Instant::now();
    let mut ttft_ms = prefill_ms;
    let mut picked: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut text = String::new();
    let mut stop_reason = "max";
    let mut stop_token = None;
    // Diagnostic reference: recompute logits from the same initial state at
    // every position, so a decode-kernel discrepancy cannot compound.
    let full_prefix = std::env::var("FULL_PREFIX_REFERENCE").as_deref() == Ok("1");
    let seq_step = std::env::var("SEQ_STEP_REFERENCE").as_deref() == Ok("1");
    for _ in 0..max_tokens {
        let token = argmax(&logits);
        if stop_ids.contains(&token) {
            stop_reason = "eos";
            stop_token = Some(token);
            break;
        }
        picked.push(token);
        if picked.len() == 1 {
            ttft_ms = started.elapsed().as_millis() as u64;
        }
        text = String::from_utf8_lossy(&tokenizer.decode(&picked)?).into_owned();
        // 协议 v3：结束围栏 ``` 即停（对象完整且文本以闭栏收尾）。必须先于
        // 对象边界判定，否则会在 JSON `}` 处提前截断、丢掉闭栏。
        if fence_stop
            && first_json_object_end(&text).is_some()
            && text.trim_end().ends_with("```")
        {
            text.truncate(text.trim_end().len());
            stop_reason = "fence";
            stop_token = Some(token);
            break;
        }
        // 对象边界优先于 stop 串：与桌面 `post_sample` 同序，避免对象后正文里的
        // 空行/角色标记先截断、把 JSON 尾巴留在文本里。
        if json_stop && let Some(end) = first_json_object_end(&text) {
            text.truncate(end);
            stop_reason = "json";
            stop_token = Some(token);
            break;
        }
        if let Some(pos) = stop_strings
            .iter()
            .filter_map(|stop| text.find(stop.as_str()))
            .min()
        {
            text.truncate(pos);
            stop_reason = "stop";
            stop_token = Some(token);
            break;
        }
        logits = if full_prefix {
            match &arm.flat {
                Some(flat) => model.state_load(&arm.state, flat)?,
                None => model.reset_state_of(&arm.state)?,
            }
            arm.state.reset_v_first_flag();
            let prefix = [tokens, picked.as_slice()].concat();
            model.forward_seq_with_state(&mut arm.state, &prefix)?
        } else if seq_step {
            model.forward_seq_with_state(&mut arm.state, &[token])?
        } else {
            model.forward_with_state(&mut arm.state, &[token])?
        };
    }
    let decode_ms = decode_started.elapsed().as_millis() as u64;
    Ok(Decoded {
        text,
        picked,
        prefill_ms,
        ttft_ms,
        decode_ms,
        stop_reason,
        stop_token,
    })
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
    let repair_enabled = std::env::var("REPAIR").is_ok_and(|v| v == "1");
    let json_stop = std::env::var("JSON_STOP").is_ok_and(|v| v == "1");
    // 协议 v3：FENCE_STOP=1 时以结束围栏 ``` 停止（与 JSON_STOP 互斥，优先围栏）。
    let fence_stop = std::env::var("FENCE_STOP").is_ok_and(|v| v == "1");
    let json_stop = json_stop && !fence_stop;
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
            let decoded = reset_and_decode(
                &mut model,
                arm,
                &tokenizer,
                &tokens,
                max_tokens,
                &stop_ids,
                &stop_strings,
                json_stop,
                fence_stop,
            )?;
            let mut repaired_text = None;
            if repair_enabled
                && serde_json::from_str::<serde_json::Value>(&strip_fences(&decoded.text)).is_err()
                && let Some(repair_prompt) =
                    build_repair_prompt(&row.prompt, "回复必须是一个合法的 JSON 对象")
            {
                let repair_tokens = tokenizer.encode(repair_prompt.as_bytes())?;
                if !repair_tokens.is_empty() {
                    let repaired = reset_and_decode(
                        &mut model,
                        arm,
                        &tokenizer,
                        &repair_tokens,
                        max_tokens,
                        &stop_ids,
                        &stop_strings,
                        json_stop,
                        fence_stop,
                    )?;
                    repaired_text = Some(repaired.text);
                }
            }
            serde_json::to_writer(
                &mut writer,
                &OutRow {
                    row_id: row.id.clone(),
                    arm: arm.label.clone(),
                    mode: arm.mode.clone(),
                    state_sha256: arm.sha256.clone(),
                    text: decoded.text,
                    token_ids: decoded.picked.clone(),
                    first_token: decoded.picked.first().copied(),
                    prefill_ms: decoded.prefill_ms,
                    ttft_ms: decoded.ttft_ms,
                    decode_ms: decoded.decode_ms,
                    repaired_text,
                    stop_reason: decoded.stop_reason.to_string(),
                    stop_token: decoded.stop_token,
                    generated_tokens: decoded.picked.len(),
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
