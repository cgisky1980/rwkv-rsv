//! 模式初始 state 文件（safetensors）的读取、校验与布局转换。
//!
//! 训练器导出的是**只有 WKV time_state** 的 BF16 张量（PyTorch `[H,V,K]` 轴序），
//! 转换器逐值扩成 F32 并保留 `[H,V,K]`；本模块负责把它映射到 rwkv-rsv 实测的
//! `State::back` 扁平布局：
//!
//! ```text
//! for layer in 0..n_layer:
//!     tmix_x   [C]        = 0
//!     tmix_rnn [H,N,N]    = time_state 原样展平（不做 K/V 转置）
//!     cmix_x   [C]        = 0
//! v_first [C] = 0
//! ```
//!
//! ★ 2026-12-09 训练端 logits 对照修正：早期版本按 `[H,V,K]→[H,K,V]` 转置写入，
//! 与训练器前向不一致（21 token 时 delta cosine 仅 0.913、top5 1/5）。改为原样
//! 展平后，同一 checkpoint 与训练端 logits 对齐到 delta cosine 0.9996、top5 5/5。
//!
//! 文件契约（任一不符即拒绝，绝不静默降级）：
//! - 张量：恰好 `blocks.{i}.att.time_state`（i = 0..n_layer），F32，形状 `[H,N,N]`；
//! - metadata：format/layout_version/mode/axes + 模型指纹（vocab/base_model/source）
//!   与协议指纹（protocol/prompt）+ run_id/created_at；
//! - `mode` 必须与调用方期望一致；`vocab_sha256`/`base_model_sha256` 必须与部署端
//!   实际文件一致。

use std::collections::BTreeMap;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// state 文件格式标识（metadata `format`）。
pub const STATE_FORMAT: &str = "ai00-x-mode-state";
/// 布局版本（metadata `layout_version`；轴序/扁平布局语义变化时必须递增）。
pub const LAYOUT_VERSION: u32 = 1;
/// 文件内张量轴序（metadata `axes`）。
pub const STATE_AXES: &str = "H,V,K";

/// 模型维度（与 [`crate::gpu_model::ModelInfo`] 同名同义）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDims {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_size: usize,
}

/// state 文件 metadata（全部为字符串键值，safetensors 的 metadata 限制）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateMetadata {
    pub format: String,
    pub layout_version: u32,
    pub mode: String,
    pub axes: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub head_size: usize,
    pub vocab_sha256: String,
    pub source_sha256: String,
    pub base_model_sha256: String,
    pub protocol_sha256: String,
    pub prompt_sha256: String,
    pub run_id: String,
    pub created_at: String,
}

/// 已加载并校验通过的模式 state。
#[derive(Clone)]
pub struct ModeState {
    /// `State::load` 可接受的扁平 F32（布局见模块文档）。
    pub flat: Vec<f32>,
    pub metadata: StateMetadata,
    /// 文件内容 SHA-256（缓存隔离与诊断用）。
    pub sha256: String,
}

impl std::fmt::Debug for ModeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModeState")
            .field("mode", &self.metadata.mode)
            .field("flat_len", &self.flat.len())
            .field("sha256", &self.sha256)
            .finish()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StateIoError {
    #[error("state 文件读取失败: {0}")]
    Io(#[from] io::Error),
    #[error("state 文件不是合法 safetensors: {0}")]
    Format(String),
    #[error("state metadata 缺失或不合法: {0}")]
    Metadata(String),
    #[error("state 指纹不匹配: {0}")]
    Fingerprint(String),
    #[error("state 形状/布局不匹配: {0}")]
    Shape(String),
}

/// 单层扁平长度：`tmix_x(C) + tmix_rnn(H·N·N) + cmix_x(C)`，末尾另有 `v_first(C)`。
pub fn per_layer_len(dims: ModelDims) -> usize {
    dims.n_embd + dims.n_head * dims.head_size * dims.head_size + dims.n_embd
}

/// `state_back` 扁平总长度。
pub fn flat_state_len(dims: ModelDims) -> usize {
    dims.n_layer * per_layer_len(dims) + dims.n_embd
}

/// 计算文件 SHA-256（小写十六进制）。用于模型/词表/state 指纹。
pub fn sha256_file(path: &Path) -> io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(hasher.finalize().as_slice()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// safetensors 0.7 的 `SafeTensors` 不暴露 metadata 读取入口，直接解头部 JSON。
fn read_metadata_map(bytes: &[u8]) -> Result<BTreeMap<String, String>, StateIoError> {
    const N_LEN: usize = 8;
    if bytes.len() < N_LEN {
        return Err(StateIoError::Format("文件短于 8 字节".to_string()));
    }
    let header_len = u64::from_le_bytes(
        bytes[..N_LEN]
            .try_into()
            .map_err(|_| StateIoError::Format("头部长度非法".to_string()))?,
    ) as usize;
    let header = bytes
        .get(N_LEN..N_LEN + header_len)
        .ok_or_else(|| StateIoError::Format("头部长度越界".to_string()))?;
    let value: serde_json::Value = serde_json::from_slice(header)
        .map_err(|e| StateIoError::Format(format!("头部 JSON 非法: {e}")))?;
    let metadata = value
        .get("__metadata__")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| StateIoError::Metadata("缺少 metadata".to_string()))?;
    Ok(metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
        .collect())
}

fn parse_usize(map: &BTreeMap<String, String>, key: &str) -> Result<usize, StateIoError> {
    let raw = map
        .get(key)
        .ok_or_else(|| StateIoError::Metadata(format!("缺少 {key}")))?;
    raw.parse::<usize>()
        .map_err(|_| StateIoError::Metadata(format!("{key} 不是整数: {raw}")))
}

fn parse_string(map: &BTreeMap<String, String>, key: &str) -> Result<String, StateIoError> {
    map.get(key)
        .cloned()
        .ok_or_else(|| StateIoError::Metadata(format!("缺少 {key}")))
}

fn parse_metadata(raw: BTreeMap<String, String>) -> Result<StateMetadata, StateIoError> {
    let layout_version = parse_string(&raw, "layout_version")?
        .parse::<u32>()
        .map_err(|_| {
            StateIoError::Metadata(format!(
                "layout_version 不是整数: {}",
                raw.get("layout_version").cloned().unwrap_or_default()
            ))
        })?;
    Ok(StateMetadata {
        format: parse_string(&raw, "format")?,
        layout_version,
        mode: parse_string(&raw, "mode")?,
        axes: parse_string(&raw, "axes")?,
        n_layer: parse_usize(&raw, "n_layer")?,
        n_embd: parse_usize(&raw, "n_embd")?,
        n_head: parse_usize(&raw, "n_head")?,
        head_size: parse_usize(&raw, "head_size")?,
        vocab_sha256: parse_string(&raw, "vocab_sha256")?,
        source_sha256: parse_string(&raw, "source_sha256")?,
        base_model_sha256: parse_string(&raw, "base_model_sha256")?,
        protocol_sha256: parse_string(&raw, "protocol_sha256")?,
        prompt_sha256: parse_string(&raw, "prompt_sha256")?,
        run_id: parse_string(&raw, "run_id")?,
        created_at: parse_string(&raw, "created_at")?,
    })
}

/// 读取并校验模式 state 文件，返回可直接 `State::load` 的扁平 F32。
///
/// `expected_mode` / `dims` / `vocab_sha256` / `base_model_sha256` 由部署端提供；
/// 任一不匹配即拒绝加载（调用方据此回退零态，不得静默继续）。
pub fn load_mode_state(
    path: &Path,
    expected_mode: &str,
    dims: ModelDims,
    vocab_sha256: &str,
    base_model_sha256: &str,
) -> Result<ModeState, StateIoError> {
    let bytes = std::fs::read(path)?;
    let sha256 = hex(Sha256::digest(&bytes).as_slice());
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| StateIoError::Format(e.to_string()))?;

    let meta = parse_metadata(read_metadata_map(&bytes)?)?;

    if meta.format != STATE_FORMAT {
        return Err(StateIoError::Metadata(format!(
            "format 必须是 {STATE_FORMAT}，实际 {}",
            meta.format
        )));
    }
    if meta.layout_version != LAYOUT_VERSION {
        return Err(StateIoError::Metadata(format!(
            "layout_version 必须是 {LAYOUT_VERSION}，实际 {}",
            meta.layout_version
        )));
    }
    if meta.axes != STATE_AXES {
        return Err(StateIoError::Metadata(format!(
            "axes 必须是 {STATE_AXES}，实际 {}",
            meta.axes
        )));
    }
    if meta.mode != expected_mode {
        return Err(StateIoError::Metadata(format!(
            "mode 不匹配：文件 {}，期望 {}",
            meta.mode, expected_mode
        )));
    }
    if meta.n_layer != dims.n_layer
        || meta.n_embd != dims.n_embd
        || meta.n_head != dims.n_head
        || meta.head_size != dims.head_size
    {
        return Err(StateIoError::Shape(format!(
            "模型维度不匹配：文件 ({},{},{},{})，部署 ({},{},{},{})",
            meta.n_layer,
            meta.n_embd,
            meta.n_head,
            meta.head_size,
            dims.n_layer,
            dims.n_embd,
            dims.n_head,
            dims.head_size
        )));
    }
    if meta.vocab_sha256 != vocab_sha256 {
        return Err(StateIoError::Fingerprint(format!(
            "vocab_sha256 不匹配：文件 {}，部署 {}",
            meta.vocab_sha256, vocab_sha256
        )));
    }
    if meta.base_model_sha256 != base_model_sha256 {
        return Err(StateIoError::Fingerprint(format!(
            "base_model_sha256 不匹配：文件 {}，部署 {}",
            meta.base_model_sha256, base_model_sha256
        )));
    }

    let n = dims.head_size;
    let h = dims.n_head;
    let c = dims.n_embd;
    let rnn = h * n * n;
    let mut flat = vec![0.0f32; flat_state_len(dims)];
    for layer in 0..dims.n_layer {
        let name = format!("blocks.{layer}.att.time_state");
        let view = st.tensor(&name).map_err(|_| {
            StateIoError::Shape(format!(
                "缺少张量 {name}（层数 {n_layer})",
                n_layer = dims.n_layer
            ))
        })?;
        if view.dtype() != safetensors::tensor::Dtype::F32 {
            return Err(StateIoError::Shape(format!(
                "{name} dtype 必须是 F32（转换器需先扩精度），实际 {:?}",
                view.dtype()
            )));
        }
        let shape = view.shape();
        if shape != [h, n, n] {
            return Err(StateIoError::Shape(format!(
                "{name} 形状必须是 [{h},{n},{n}]，实际 {shape:?}"
            )));
        }
        let src: &[f32] = bytemuck::cast_slice(view.data());
        let base = layer * per_layer_len(dims);
        let rnn_dst = &mut flat[base + c..base + c + rnn];
        // 文件 [H,V,K] 与 rwkv-rsv 内核 tmix_rnn 的扁平布局一致：原样展平。
        // 转置假设已被训练端 logits 对照否定（见模块文档与实施记录 §8.7）。
        rnn_dst.copy_from_slice(src);
    }

    Ok(ModeState {
        flat,
        metadata: meta,
        sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};

    fn dims() -> ModelDims {
        ModelDims {
            n_layer: 2,
            n_embd: 8,
            n_head: 2,
            head_size: 4,
        }
    }

    fn meta_json(mode: &str, dims: ModelDims) -> std::collections::HashMap<String, String> {
        let mut m = std::collections::HashMap::new();
        m.insert("format".into(), STATE_FORMAT.into());
        m.insert("layout_version".into(), LAYOUT_VERSION.to_string());
        m.insert("mode".into(), mode.into());
        m.insert("axes".into(), STATE_AXES.into());
        m.insert("n_layer".into(), dims.n_layer.to_string());
        m.insert("n_embd".into(), dims.n_embd.to_string());
        m.insert("n_head".into(), dims.n_head.to_string());
        m.insert("head_size".into(), dims.head_size.to_string());
        m.insert("vocab_sha256".into(), "vocab".into());
        m.insert("source_sha256".into(), "source".into());
        m.insert("base_model_sha256".into(), "base".into());
        m.insert("protocol_sha256".into(), "protocol".into());
        m.insert("prompt_sha256".into(), "prompt".into());
        m.insert("run_id".into(), "run".into());
        m.insert("created_at".into(), "2026-12-09T00:00:00Z".into());
        m
    }

    /// 写入一个非对称 time_state（值 = h*1000 + v*10 + k），便于检查转置方向。
    fn write_fixture(path: &Path, mode: &str, dims: ModelDims) -> Vec<f32> {
        let mut expected_rnn = Vec::new();
        let mut tensors = Vec::new();
        let mut buffers: Vec<Vec<f32>> = Vec::new();
        for layer in 0..dims.n_layer {
            let mut data = vec![0.0f32; dims.n_head * dims.head_size * dims.head_size];
            for h in 0..dims.n_head {
                for v in 0..dims.head_size {
                    for k in 0..dims.head_size {
                        data[h * dims.head_size * dims.head_size + v * dims.head_size + k] =
                            (layer * 100_000 + h * 1000 + v * 10 + k) as f32;
                    }
                }
            }
            expected_rnn.push(data.clone());
            buffers.push(data);
        }
        for (layer, data) in buffers.iter().enumerate() {
            let view = TensorView::new(
                Dtype::F32,
                vec![dims.n_head, dims.head_size, dims.head_size],
                bytemuck::cast_slice(data),
            )
            .unwrap();
            tensors.push((format!("blocks.{layer}.att.time_state"), view));
        }
        let meta = meta_json(mode, dims);
        let bytes = safetensors::serialize(tensors, Some(meta)).unwrap();
        std::fs::write(path, bytes).unwrap();
        expected_rnn.concat()
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("rwkv-rsv-state-io-{}-{name}", std::process::id()));
        p
    }

    /// 文件 [H,V,K] 原样展平（K/V 不转置；方向由训练端 logits 对照确定）。
    #[test]
    fn loads_time_state_into_flat_layout() {
        let dims = dims();
        let path = temp_path("ok.safetensors");
        let file_values = write_fixture(&path, "dispatch", dims);
        let state = load_mode_state(&path, "dispatch", dims, "vocab", "base").unwrap();
        let _ = std::fs::remove_file(&path);

        let c = dims.n_embd;
        let n = dims.head_size;
        let per = per_layer_len(dims);
        assert_eq!(state.flat.len(), flat_state_len(dims));
        for layer in 0..dims.n_layer {
            let base = layer * per;
            // tmix_x / cmix_x 必须为零（只有 WKV state 被训练）。
            assert!(state.flat[base..base + c].iter().all(|v| *v == 0.0));
            assert!(
                state.flat[base + c + dims.n_head * n * n..base + per]
                    .iter()
                    .all(|v| *v == 0.0)
            );
            // 原样映射：flat[h,v,k] = file[h,v,k]。
            for h in 0..dims.n_head {
                for v in 0..n {
                    for k in 0..n {
                        let file = (layer * 100_000 + h * 1000 + v * 10 + k) as f32;
                        let got = state.flat[base + c + h * n * n + v * n + k];
                        assert_eq!(got, file, "layer {layer} h {h} v {v} k {k}");
                    }
                }
            }
        }
        // 末尾 v_first 为零。
        assert!(state.flat[dims.n_layer * per..].iter().all(|v| *v == 0.0));
        assert_eq!(state.metadata.mode, "dispatch");
        assert_eq!(state.sha256.len(), 64);
        // 非对称夹具：原样展平后与文件逐值一致（首两个值即证明没有转置）。
        let rnn_start = c;
        assert_eq!(
            state.flat[rnn_start..rnn_start + 2],
            file_values[..2],
            "state should keep file order"
        );
    }

    #[test]
    fn rejects_mode_vocab_and_dimension_mismatches() {
        let dims = dims();
        let path = temp_path("reject.safetensors");
        write_fixture(&path, "dispatch", dims);
        assert!(matches!(
            load_mode_state(&path, "chat", dims, "vocab", "base"),
            Err(StateIoError::Metadata(_))
        ));
        assert!(matches!(
            load_mode_state(&path, "dispatch", dims, "other", "base"),
            Err(StateIoError::Fingerprint(_))
        ));
        assert!(matches!(
            load_mode_state(&path, "dispatch", dims, "vocab", "other"),
            Err(StateIoError::Fingerprint(_))
        ));
        let wider = ModelDims { n_embd: 16, ..dims };
        assert!(matches!(
            load_mode_state(&path, "dispatch", wider, "vocab", "base"),
            Err(StateIoError::Shape(_))
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_missing_tensor_and_bad_dtype() {
        let dims = dims();
        let path = temp_path("missing.safetensors");
        let meta = meta_json("chat", dims);
        let bytes = safetensors::serialize(Vec::<(String, TensorView)>::new(), Some(meta)).unwrap();
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            load_mode_state(&path, "chat", dims, "vocab", "base"),
            Err(StateIoError::Shape(_))
        ));

        let f16_path = temp_path("f16.safetensors");
        let data = vec![0u16; dims.n_head * dims.head_size * dims.head_size];
        let view = TensorView::new(
            Dtype::BF16,
            vec![dims.n_head, dims.head_size, dims.head_size],
            bytemuck::cast_slice(&data),
        )
        .unwrap();
        let bytes = safetensors::serialize(
            vec![("blocks.0.att.time_state".to_string(), view)],
            Some(meta_json("chat", dims)),
        )
        .unwrap();
        std::fs::write(&f16_path, bytes).unwrap();
        assert!(matches!(
            load_mode_state(&f16_path, "chat", dims, "vocab", "base"),
            Err(StateIoError::Shape(_))
        ));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&f16_path);
    }

    #[test]
    fn sha256_file_matches_known_value() {
        let path = temp_path("sha.txt");
        std::fs::write(&path, b"abc").unwrap();
        let got = sha256_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            got,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
