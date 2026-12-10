//! 模式初始 state 导入与前向验证（阶段 2 ABI 夹具）。
//!
//! 环境变量：
//! - `MODEL_PATH`（必填）`.st` 模型；
//! - `VOCAB_JSON`（必填）词表；
//! - `STATE_PATH`（可选）`states/<mode>.safetensors`；缺省只做零态往返；
//! - `STATE_MODE`（默认 `dispatch`）期望模式；
//! - `PROMPT`（默认一条中英混合短句）用于前向对照；
//! - `TOKENS`（可选）逗号分隔 token id，替代 PROMPT 分词（跨栈对齐时用）；
//! - `LOGITS_OUT`（可选）前缀：把零态/模式态最后位置 logits 写成 F32 原始数组
//!   （`<前缀>-zero.f32` / `<前缀>-mode.f32`，训练端探针对照用）；
//! - `LOGITS_ALL=1`（可选）另写逐位置 logits `<前缀>-zero-all.f32` /
//!   `<前缀>-mode-all.f32`（扁平 [T, vocab]，T ≤ 8）；
//! - `DECODE_SUFFIX_LEN`（可选）将末尾指定数量的 token 逐个解码，
//!   另存最后位置的 `<前缀>-decode.f32` 供同一输入的两条前向路径对照；
//! - `VOCAB_SHA256` / `BASE_MODEL_SHA256`（可选）跳过重新计算。
//!
//! 输出 JSON 报告（stdout）：往返 max_diff、零态/模式态 logits 最大差、首 token top-5。
//!
//! 用法：
//! ```powershell
//! $env:MODEL_PATH="...\rwkv-3B-g1m-1130-int8.st"; $env:VOCAB_JSON="...\vocab.json"
//! cargo run --release --example state_import
//! ```

use std::error::Error;
use std::path::Path;

use rwkv_rsv::gpu_model::{Bundle, ModelBuilder};
use rwkv_rsv::state_io::{self, ModelDims};
use rwkv_rsv::tokenizer::Tokenizer;
use serde::Serialize;
use serde_json::json;

#[derive(Serialize)]
struct TopToken {
    token: u32,
    logit: f32,
}

fn top_k(logits: &[f32], k: usize) -> Vec<TopToken> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    idx.into_iter()
        .take(k)
        .map(|i| TopToken {
            token: i as u32,
            logit: logits[i],
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// 阶段 2 对齐：把最后 token logits 写成 F32 原始数组，供训练端探针比对。
fn write_logits(prefix: &str, arm: &str, logits: &[f32]) -> Result<(), Box<dyn Error>> {
    let path = format!("{prefix}-{arm}.f32");
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(&path, bytes)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let model_path = std::env::var("MODEL_PATH")?;
    let vocab_path = std::env::var("VOCAB_JSON")?;
    let prompt = std::env::var("PROMPT")
        .unwrap_or_else(|_| "User: 你好，今天天气怎么样？\n\nAssistant: ".to_string());

    let Bundle { mut model, .. } = ModelBuilder::new(&model_path).build()?;
    let info = model.info();
    let dims = ModelDims {
        n_layer: info.num_layer,
        n_embd: info.num_emb,
        n_head: info.num_head,
        head_size: info.head_size,
    };
    let vocab = std::fs::read_to_string(&vocab_path)?;
    let tokenizer = Tokenizer::new(&vocab)?;
    let tokens: Vec<u32> = match std::env::var("TOKENS") {
        Ok(raw) => raw
            .split(',')
            .filter(|piece| !piece.trim().is_empty())
            .map(|piece| piece.trim().parse::<u32>())
            .collect::<Result<_, _>>()?,
        Err(_) => tokenizer.encode(prompt.as_bytes())?,
    };
    if tokens.is_empty() {
        return Err("prompt 分词为空".into());
    }

    // 1) State::new → back → load → back 必须逐位一致。
    let zero = model.create_state()?;
    let flat = model.state_back(&zero)?;
    let mut restored = model.create_state()?;
    model.state_load(&restored, &flat)?;
    let flat2 = model.state_back(&restored)?;
    let roundtrip_diff = max_abs_diff(&flat, &flat2);

    // 2) 零态与「往返态」相同 prompt 前向一致（v_first 标志须复位）。
    let mut zero_state = model.create_state()?;
    let zero_logits = model.forward_seq_with_state(&mut zero_state, &tokens)?;
    if let Ok(prefix) = std::env::var("LOGITS_OUT") {
        write_logits(&prefix, "zero", &zero_logits)?;
        if std::env::var("LOGITS_ALL").is_ok_and(|v| v == "1") {
            let mut all_state = model.create_state()?;
            let all = model.forward_seq_logits_with_state(&mut all_state, &tokens)?;
            write_logits(&prefix, "zero-all", &all)?;
        }
    }
    restored.reset_v_first_flag();
    let restored_logits = model.forward_seq_with_state(&mut restored, &tokens)?;
    let roundtrip_logits_diff = max_abs_diff(&zero_logits, &restored_logits);

    // 3) 可选：模式 state 装载与前向对照。
    let mut mode_report = json!(null);
    if let Ok(state_path) = std::env::var("STATE_PATH") {
        let mode = std::env::var("STATE_MODE").unwrap_or_else(|_| "dispatch".to_string());
        let vocab_sha = match std::env::var("VOCAB_SHA256") {
            Ok(v) => v,
            Err(_) => state_io::sha256_file(Path::new(&vocab_path))?,
        };
        let base_sha = match std::env::var("BASE_MODEL_SHA256") {
            Ok(v) => v,
            Err(_) => state_io::sha256_file(Path::new(&model_path))?,
        };
        let loaded =
            state_io::load_mode_state(Path::new(&state_path), &mode, dims, &vocab_sha, &base_sha)?;
        // 校验：装载后回读应与文件扁平布局一致。WKV 状态在设备上按 fp16 存储
        // （`WKV_STATE_F16` 默认开），非零 state 回读只保证一个 fp16 ulp 内；
        // 零态往返仍是严格 0（见上方 roundtrip）。
        let mut mode_state = model.create_state()?;
        model.state_load(&mode_state, &loaded.flat)?;
        let mode_flat = model.state_back(&mode_state)?;
        let load_back_diff = max_abs_diff(&loaded.flat, &mode_flat);
        let max_abs = loaded.flat.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let f16_ulp_bound = max_abs * 2f32.powi(-10);

        mode_state.reset_v_first_flag();
        let mode_logits = model.forward_seq_with_state(&mut mode_state, &tokens)?;
        if let Ok(prefix) = std::env::var("LOGITS_OUT") {
            write_logits(&prefix, "mode", &mode_logits)?;
            if let Ok(value) = std::env::var("DECODE_SUFFIX_LEN") {
                let suffix: usize = value.parse()?;
                if suffix == 0 || suffix >= tokens.len() {
                    return Err("DECODE_SUFFIX_LEN must leave a nonempty prefix and suffix".into());
                }
                let split = tokens.len() - suffix;
                let mut stepped = model.create_state()?;
                model.state_load(&stepped, &loaded.flat)?;
                stepped.reset_v_first_flag();
                model.forward_seq_with_state(&mut stepped, &tokens[..split])?;
                let mut logits = Vec::new();
                for token in &tokens[split..] {
                    logits = model.forward_with_state(&mut stepped, &[*token])?;
                }
                write_logits(&prefix, "decode", &logits)?;
            }
            if std::env::var("LOGITS_ALL").is_ok_and(|v| v == "1") {
                let mut all_state = model.create_state()?;
                model.state_load(&all_state, &loaded.flat)?;
                all_state.reset_v_first_flag();
                let all = model.forward_seq_logits_with_state(&mut all_state, &tokens)?;
                write_logits(&prefix, "mode-all", &all)?;
            }
        }
        let zero_vs_mode_logits_diff = max_abs_diff(&zero_logits, &mode_logits);
        let zero_top = top_k(&zero_logits, 5);
        let mode_top = top_k(&mode_logits, 5);
        mode_report = json!({
            "mode": loaded.metadata.mode,
            "state_sha256": loaded.sha256,
            "flat_len": loaded.flat.len(),
            "flat_state_len": state_io::flat_state_len(dims),
            "load_back_max_diff": load_back_diff,
            "load_back_exact": load_back_diff == 0.0,
            "load_back_within_f16_ulp": load_back_diff <= f16_ulp_bound,
            "load_back_f16_ulp_bound": f16_ulp_bound,
            "zero_vs_mode_logits_max_diff": zero_vs_mode_logits_diff,
            "zero_top5": zero_top,
            "mode_top5": mode_top,
            "same_top1": zero_top.first().map(|t| t.token) == mode_top.first().map(|t| t.token),
        });
    }

    let report = json!({
        "model": model_path,
        "vocab": vocab_path,
        "dims": {
            "n_layer": dims.n_layer,
            "n_embd": dims.n_embd,
            "n_head": dims.n_head,
            "head_size": dims.head_size,
        },
        "prompt_tokens": tokens.len(),
        "prompt_token_ids": tokens,
        "roundtrip_max_diff": roundtrip_diff,
        "roundtrip_exact": roundtrip_diff == 0.0,
        "roundtrip_logits_max_diff": roundtrip_logits_diff,
        "roundtrip_logits_exact": roundtrip_logits_diff == 0.0,
        "mode_state": mode_report,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
