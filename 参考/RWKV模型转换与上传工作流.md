# RWKV 模型转换与上传工作流（pth → st → int6/int8 → MS/HF）

> 2026-08-31 首次整理（g1j 2.9b → rwkv7-3B-int8.st 实战记录）。工具链已收敛到本仓库，
> 此后按本文档操作即可，无需再找 ai00_server / niceui 的散落脚本。

## 工具链（全部在 `rwkv-rsv/tools/`，uv 直跑）

| 脚本 | 用途 | 来源 |
|---|---|---|
| `convert_pth_to_st.py` | RWKV7 原生 `.pth`（bf16）→ `.st`（fp16 safetensors）。**键名即 rwkv-rsv 原生键，不转置不改名**（RWKV7 的 att.w1/w2/a1/a2/g1/g2/v1/v2 低秩矩阵按 pth 原始 `[in,out]` 方向保留，运行时按该方向计算） | 本仓库自有 |
| `quantize_any4.py` | `.st` 离线量化：`--bits 8` = int8 非对称 per-group(128)（**部署默认**，近无损，需显式传）；`--bits 6` = int6 对称 per-group（lo4+hi2 双平面，`--int6-layout n` 为 Vulkan 必需；当前 CLI 默认，但 2026-11-18 起不再是部署默认）；`--bits 4` = any4（k-means LUT） | 本仓库自有 |
| `convert_safetensors.py` | ai00_server 旧版转换器（带 time_maa 改名/低秩转置），**RWKV7 不要用**（会转置错方向），仅老版本模型参考 | 2026-08-31 自 `C:\work\ai00_server\assets\scripts` 归档 |
| `convert_tokenizer.py` / `json2kbnf.py` | tokenizer / 语法转换（伴生工具） | 同上 |
| `client/scripts/sync-models.py` | 本地 models 目录 → ModelScope + HuggingFace 全量同步 + manifest 重建 | client 仓库 |

依赖运行方式：脚本带 PEP 723 头（pytorch-cu124 index），`uv run tools/xxx.py` 即可。

## 标准流水线（项目默认 int8；以 g1m 2.9b 20261130 → rwkv-3B-g1m-1130-int8.st 为例）

```powershell
# 1. pth → fp16 st（~5.5GB，~10s）
uv run rwkv-rsv/tools/convert_pth_to_st.py `
  --in ".ai00-x-dev\rwkv-build\g1m-1130\rwkv7-g1m-2.9b-20261130-ctx65536.pth" `
  --out ".ai00-x-dev\rwkv-build\g1m-1130\rwkv-3B-g1m-1130.fp16.st"

# 2. fp16 st → int8 st（项目默认；近无损，CUDA/Vulkan 通用）
uv run rwkv-rsv/tools/quantize_any4.py --bits 8 `
  --in ".ai00-x-dev\rwkv-build\g1m-1130\rwkv-3B-g1m-1130.fp16.st" `
  --out "client\.ai00-x-dev\models\rwkv\rwkv-3B-g1m-1130-int8.st" `
  --report "rwkv-rsv\参考\int8量化报告-g1m-2.9b-20261130.md"

# 3. 结构校验
uv run rwkv-rsv/tools/verify_st.py "client\.ai00-x-dev\models\rwkv\rwkv-3B-g1m-1130-int8.st"
```

可选 int6 档用 `--bits 6 --int6-layout n`，产出 `...-int6.st`（与 int8 分文件名，互不覆盖）。
2026-11-18 实测 int6 默认档 CE +1.40 nats、显存多 1.9 GB，已回退 int8 为默认。

验收标准：量化器输出 `权重级验收: PASS`（int8 实测 avg_cos≈0.9999、avg_rel≈0.6%；
int6 实测 avg_cos≈0.9995、avg_rel≈2.7%）＋ `verify_st.py` 结构校验 PASS ＋
`model_info` 真机加载 probe。

## 上传（MS + HF 替换旧文件）

全量同步用 `sync-models.py`（要求本地 models 目录为完整镜像，否则 manifest 全量重建会
**抹掉未在本地目录中的组件**——危险）。单文件替换/改名用补丁式脚本（本轮为
`client/test/upload-rwkv-rename.py`，一次性脚本，用后已删）：

1. 拉远端 `manifest.json`（MS base）→ 只增删目标条目、本地实算 sha256 → 绝不全量重建
2. HF：`HfApi.upload_file`（新文件 + manifest）+ `delete_file`（旧文件）
3. MS：git clone（`GIT_LFS_SKIP_SMUDGE=1` + `lfs.concurrenttransfers=1` 等 LFS 稳定参数，
   凭据在 `~/.modelscope/credentials`）→ 拷新文件 + `git rm` 旧文件 + 写 manifest → push
4. 先 `--dry-run` 核对清单再实跑

## 档位统一命名（进行中）

| 档位 | 旧文件 | 新文件（统一名） | 状态 |
|---|---|---|---|
| 3B | `rwkv/rwkv-3B-g1m-pre-int8.st`、`rwkv/rwkv-3B-g1m-pre-int6.st`（g1m temp-6056，回滚件） | `rwkv/rwkv-3B-g1m-1130-int8.st` | ✅ 2026-12-01 换权重（**g1m 2.9b 20261130，ctx65536**；int8 3,295,783,296 B，默认）；上一轮 g1m temp-6056 见 [2026-11-17 实施记录](../../参考/2026-11-17-RWKV-G1M-3B-ctx65536模型替换-实施记录.md)；2026-11-18 起默认从 int6 回退 int8（[质量对照](../../参考/2026-11-18-新3B-g1m与旧g1l质量与长上下文对照.md)） |
| 7B | `rwkv/rwkv7-g1i-7.2b/rwkv7-g1i-7.2b.int8.st` | `rwkv/rwkv7-7B-int8.st` | 🗑️ 2026-10-31 退役（文件从本地与 manifest 双端删除，router sidecar 的 `--tier-models 7b` 入口一并移除；远端仓库文件需同步删） |
| 13B | （仓库尚无文件） | `rwkv/rwkv7-13B-int8.st` | ⏳ 等权重就绪 |

3B 自 2026-11-17 起采用**带版本号 + 位宽的文件名**：`rwkv-3B-<generation>-<tag>-int<bits>.st`
（当前默认 int8 = `rwkv-3B-g1m-1130-int8.st`；旧 `rwkv-3B-g1m-pre-int8.st` /
`rwkv-3B-g1m-pre-int6.st` / `rwkv7-3B-int8.st` 保留回滚）。文件名唯一来源是
`client/src/apps/desktop/src/rwkv_llm.rs` 的 `RWKV_3B_MODEL_FILE`，换版本或换位宽只改这一行；
档位 key 仍是稳定的 `rwkv-3b`，前端 / 路由 / manifest 组件名不随版本或位宽变化。
就绪判定为“精确文件名优先，体积区间回退”。

vocab 三档共用顶层 `rwkv/vocab.json`（65536 World 词表；7B 独立 vocab 子目录待 7B 迁移时一并收敛）。

## 坑位记录

- **低秩转置**：ai00_server 的 `convert_safetensors.py` 会转置 w1/w2/...，RWKV7 原生 pth
  键名已与 rwkv-rsv 一致且方向正确，**再转置会算错**。用 `convert_pth_to_st.py`。
- **manifest 全量重建**：`sync-models.py` 从本地目录重建 manifest，本地目录不全 = 组件丢失。
  单文件操作必须走补丁式更新。
- **int8_idx 形状**：量化器产出 3D `[M, K/128, 128]`（group 打包）与 2D `[M, K]` 字节布局等价，
  rwkv-rsv 加载按字节量处理，两者皆可。
- **int6 位宽与后端**：int6 是可选档（非默认），必须配 `--int6-layout n`——Vulkan 只吃
  N-major，M-major 会被明确拒绝并提示改用 n；CUDA N-major decode 约为 int8 的 1.23×，
  **Vulkan decode 比 int8 慢约 3.2×**（prefill 打平）。且 2026-11-18 实测 int6 默认档
  CE +1.40 nats，故项目默认回退 int8。
- **新旧文件同体积**：g1i/g1j/g1l/g1m 2.9–3b int8 均为 3,295,783,296 B（同架构）。因此
  目录里同时存在新旧权重时**不能只按体积区间判就绪**；`rwkv_builtin_catalog` 已改为
  “精确文件名优先，体积区间回退”，升级不删旧文件也不会误选。
