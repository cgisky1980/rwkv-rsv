# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""`examples/state_ab` 输出（NDJSON）的配对报告。

口径（与计划 §7.2 对齐）：
- 每条输入每个臂保留首次原文；`--gold` 提供期望（`kind` 或 `text`）时另算严格正确率；
- 决策类输入按 JSON 可解析 + `kind` 匹配计分；聊天类输入按归一化文本匹配计分；
- 与 `--reference` 臂（默认 zero）逐条配对：文本一致率、首 token 一致率、赢/输；
- 时延只报分位数，不混入质量结论。

用法：
  uv run tools/state_ab_report.py --in ab.ndjson --out report.json [--gold gold.jsonl]
                                  [--reference zero]
"""

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    pos = min(len(values) - 1, max(0, round(q * (len(values) - 1))))
    return values[pos]


def parse_decision(text: str) -> dict | None:
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        value = json.loads(raw)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def norm_text(text: str) -> str:
    return re.sub(r"\s+", "", text).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default="")
    ap.add_argument("--reference", default="zero")
    args = ap.parse_args()

    rows = load_jsonl(Path(args.inp))
    gold = {row["id"]: row for row in load_jsonl(Path(args.gold))} if args.gold else {}

    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["row_id"]] = row

    report: dict = {"input": args.inp, "rows": len(rows), "reference": args.reference, "arms": {}}
    ref = by_arm.get(args.reference, {})

    for arm, per_row in sorted(by_arm.items()):
        arm_report: dict = {"rows": len(per_row)}
        strict_ok = 0
        decision_ok = 0
        decision_n = 0
        text_ok = 0
        text_n = 0
        json_valid = 0
        emitted_n = 0
        prefill_ms = []
        decode_ms = []
        for row_id, row in per_row.items():
            emitted_n += 1
            prefill_ms.append(row.get("prefill_ms", 0))
            decode_ms.append(row.get("decode_ms", 0))
            g = gold.get(row_id)
            if g is not None:
                if "kind" in g:
                    decision_n += 1
                    parsed = parse_decision(row.get("text", ""))
                    if parsed is not None:
                        json_valid += 1
                        if parsed.get("kind") == g["kind"]:
                            decision_ok += 1
                elif "text" in g:
                    text_n += 1
                    if norm_text(g["text"]) == norm_text(row.get("text", "")):
                        text_ok += 1
                if "kind" in g or "text" in g:
                    same_kind = True
                    if "kind" in g:
                        parsed = parse_decision(row.get("text", ""))
                        same_kind = parsed is not None and parsed.get("kind") == g["kind"]
                    else:
                        same_kind = norm_text(row.get("text", "")) == norm_text(g["text"])
                    strict_ok += 1 if same_kind else 0
        arm_report["json_valid_rate"] = round(json_valid / decision_n, 4) if decision_n else None
        arm_report["decision_kind_accuracy"] = round(decision_ok / decision_n, 4) if decision_n else None
        arm_report["chat_text_accuracy"] = round(text_ok / text_n, 4) if text_n else None
        arm_report["strict_accuracy"] = (
            round(strict_ok / (decision_n + text_n), 4) if decision_n + text_n else None
        )
        arm_report["prefill_ms"] = {
            "p50": pct(prefill_ms, 0.5),
            "p95": pct(prefill_ms, 0.95),
        }
        arm_report["decode_ms"] = {
            "p50": pct(decode_ms, 0.5),
            "p95": pct(decode_ms, 0.95),
        }
        if arm != args.reference:
            same_text = 0
            same_first = 0
            paired = 0
            for row_id, row in per_row.items():
                other = ref.get(row_id)
                if other is None:
                    continue
                paired += 1
                if norm_text(row.get("text", "")) == norm_text(other.get("text", "")):
                    same_text += 1
                if row.get("first_token") is not None and row.get("first_token") == other.get("first_token"):
                    same_first += 1
            arm_report["paired_with_reference"] = {
                "rows": paired,
                "same_text_rate": round(same_text / paired, 4) if paired else None,
                "same_first_token_rate": round(same_first / paired, 4) if paired else None,
            }
        report["arms"][arm] = arm_report

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
