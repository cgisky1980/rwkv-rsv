# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""`examples/state_ab` 输出（NDJSON）的配对报告。

口径（计划 §7.2）：
- 每条输入每个臂保留**首次原文**；
- `first_valid`：原文严格 JSON（Decision）或严格情绪行（chat）；
- `normalized_json_valid_rate`：去掉 Markdown 围栏后重新解析（宿主 parseDecision 同口径）；
- `repair_round_rate` / `repair_json_valid_rate`：首轮失败后宿主式修复轮触发率与合法率
  （`REPAIR=1` 产出 `repaired_text`）；
- `host_first_ok_rate`：仅首轮宿主校验通过率；`host_ok_rate` / `host_kind_accuracy`
  为首轮 + 修复轮后的**最终**宿主结果；
- `strict_semantic_rate`：首次原文即 JSON、kind/steps 齐全、必填字段
  （search.query / clarify.question / navigate.url / followup.taskId）由模型
  自己给出，再经宿主校验且 kind 与 gold 一致的比例——不把宿主补字段算作语义正确；
- `host_*` 规则：按宿主 `validateDecision` 的确定性规则（补齐 steps/query、URL 规范化、
  候选 ID 校验）判定；
- 与 `--reference` 臂逐条配对（文本/首 token 一致率）；
- 时延只报分位数，不混入质量结论。

用法：
  uv run tools/state_ab_report.py --in ab.ndjson --out report.json --gold eval/dev.jsonl
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

KINDS = ["qa", "vision", "search", "desktop", "navigate", "delegate",
         "followup", "projects", "tasks", "clarify"]
EMOTIONS = ("neutral", "happy", "concerned", "curious", "calm")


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


def strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)


def parse_json(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def first_json_object(text: str) -> dict | None:
    """诊断用：取出输出中第一个括号配平的 JSON 对象（不改变宿主口径）。"""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(text[start : index + 1])
                    except Exception:
                        break
                    return value if isinstance(value, dict) else None
        start = text.find("{", start + 1)
    return None


def normalize_url(raw: str | None, request: str) -> str | None:
    candidate = raw.strip() if isinstance(raw, str) else ""
    explicit = re.search(r"https?://[^\s，。！？、“”<>]+", request or "", re.I)
    if explicit:
        candidate = explicit.group(0)
    if (not candidate or candidate == "百度") and "百度" in (request or ""):
        candidate = "www.baidu.com"
    if re.match(r"^(?:[\w-]+\.)+[a-z]{2,}(?=[:/?#]|$)", candidate, re.I):
        candidate = "https://" + candidate
    try:
        from urllib.parse import urlparse
        parsed = urlparse(candidate)
        if parsed.scheme in ("http", "https") and not parsed.username and not parsed.password:
            return candidate
    except Exception:
        return None
    return None


def host_validate(value: dict | None, request: str, snapshot: dict) -> dict | None:
    """镜像宿主 validateDecision 的确定性部分；失败返回 None。"""
    if not isinstance(value, dict) or value.get("kind") not in KINDS:
        return None
    value = dict(value)
    kind = value["kind"]
    if "steps" not in value and kind in ("qa", "search", "clarify"):
        value["steps"] = []
    steps = value.get("steps")
    if not isinstance(steps, list) or not all(isinstance(s, str) and s.strip() for s in steps):
        return None
    if kind == "search":
        query = value.get("query")
        value["query"] = (query.strip() if isinstance(query, str) else "") or (request or "").strip()
    for key in ("projectId", "workbenchId", "taskId", "url", "question", "query"):
        if key in value and (not isinstance(value[key], str) or not value[key].strip()):
            return None
    if kind == "clarify" and not value.get("question"):
        return None
    if kind == "navigate":
        target = normalize_url(value.get("url"), request)
        if not target:
            return {"kind": "clarify", "steps": [], "question": "要打开哪个网址？请发我完整链接。"}
        value["url"] = target
    projects = {p.get("id") for p in snapshot.get("projects", [])}
    workbenches = {w.get("id") for w in snapshot.get("workbenches", [])} | {"tasks"}
    tasks = {t.get("id"): t for t in snapshot.get("tasks", [])}
    if value.get("projectId") and value["projectId"] not in projects:
        return None
    if value.get("workbenchId") and value["workbenchId"] not in workbenches:
        return None
    if value.get("taskId"):
        task = tasks.get(value["taskId"])
        if task is None or (value.get("projectId") and task.get("projectId") != value["projectId"]):
            return None
    return value


def validate_chat(text: str) -> list[tuple[str, str]]:
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(
            r"^(.+?)\s*\[(neutral|happy|concerned|curious|calm)\]\s*$", line, re.I
        )
        if not match:
            raise ValueError("bad line")
        sentence = match.group(1).strip()
        if not sentence or re.search(
            r"\[(?:neutral|happy|concerned|curious|calm)\]", sentence, re.I
        ):
            raise ValueError("bad line")
        lines.append((match.group(2).lower(), sentence))
    if not lines:
        raise ValueError("empty")
    return lines


def normalize_chat(text: str) -> str:
    """把旧的行首标签移到句末，便于按句末协议统计格式率。"""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = re.match(
            r"^\[(neutral|happy|concerned|curious|calm)\]\s*(.+)$", line, re.I
        )
        if match and not re.search(
            r"\[(?:neutral|happy|concerned|curious|calm)\]\s*$", match.group(2), re.I
        ):
            line = f"{match.group(2).strip()}[{match.group(1).lower()}]"
        out.append(line)
    return "\n".join(out)


def norm_text(text: str) -> str:
    return re.sub(r"\s+", "", text).strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gold", default="")
    ap.add_argument("--reference", default="zero")
    ap.add_argument("--index", default="", help="index/dev.jsonl；提供时按 language 分层")
    ap.add_argument("--fence", action="store_true",
                    help="协议 v3：首次原文先剥离 ```json 围栏再判严格 JSON（first/strict 口径）")
    args = ap.parse_args()

    rows = load_jsonl(Path(args.inp))
    gold = {row["id"]: row for row in load_jsonl(Path(args.gold))} if args.gold else {}
    index = (
        {row["row_id"]: row for row in load_jsonl(Path(args.index))} if args.index else {}
    )

    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["row_id"]] = row

    report: dict = {"input": args.inp, "rows": len(rows), "reference": args.reference, "arms": {}}
    ref = by_arm.get(args.reference, {})

    for arm, per_row in sorted(by_arm.items()):
        arm_report: dict = {"rows": len(per_row)}
        decision_n = 0
        first_json = normalized_json = contained_json = 0
        repair_round = repair_json = 0
        host_first_ok = host_ok = host_kind_ok = semantic_ok = 0
        contained_host_ok = contained_final_host_ok = 0
        chat_n = 0
        raw_fmt = norm_fmt = text_ok = 0
        prefill_ms, decode_ms, ttft_ms = [], [], []
        lang_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"rows": 0, "first_json": 0, "host_ok": 0, "kind_ok": 0, "semantic_ok": 0}
        )
        chat_lang_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"rows": 0, "format": 0, "text": 0}
        )
        for row_id, row in per_row.items():
            prefill_ms.append(row.get("prefill_ms", 0))
            decode_ms.append(row.get("decode_ms", 0))
            ttft_ms.append(row.get("ttft_ms", 0))
            g = gold.get(row_id)
            if not g:
                continue
            text = row.get("text", "")
            if "kind" in g:
                decision_n += 1
                lang = (index.get(row_id) or {}).get("language", "unknown")
                lang_stats[lang]["rows"] += 1
                raw = parse_json(strip_fences(text) if args.fence else text.strip())
                if raw is not None:
                    first_json += 1
                    lang_stats[lang]["first_json"] += 1
                normalized = parse_json(strip_fences(text))
                if normalized is not None:
                    normalized_json += 1
                host = host_validate(normalized, g.get("request", ""), g.get("snapshot", {}))
                if host is not None:
                    host_first_ok += 1
                # 严格语义口径：首次原文必须是 JSON，kind/steps 齐全，
                # 且 search.query、clarify.question、navigate.url、followup.taskId
                # 由模型自己给出（不依赖宿主补字段/把 navigate 修成 clarify），
                # 再经同一宿主校验且 kind 与 gold 一致。
                semantic = None
                if raw is not None:
                    kind = raw.get("kind")
                    complete = kind in KINDS and isinstance(raw.get("steps"), list)
                    if complete and kind == "search":
                        complete = isinstance(raw.get("query"), str) and bool(raw["query"].strip())
                    elif complete and kind == "clarify":
                        complete = isinstance(raw.get("question"), str) and bool(raw["question"].strip())
                    elif complete and kind == "navigate":
                        complete = (
                            isinstance(raw.get("url"), str)
                            and normalize_url(raw["url"], g.get("request", "")) is not None
                        )
                    elif complete and kind == "followup":
                        complete = isinstance(raw.get("taskId"), str) and bool(raw["taskId"].strip())
                    if complete:
                        semantic = host_validate(raw, g.get("request", ""), g.get("snapshot", {}))
                if semantic is not None and semantic.get("kind") == g["kind"]:
                    semantic_ok += 1
                    lang_stats[lang]["semantic_ok"] += 1
                repaired_text = row.get("repaired_text")
                contained = first_json_object(text)
                contained_final = None
                if contained is not None:
                    contained_json += 1
                    contained_host = host_validate(
                        contained, g.get("request", ""), g.get("snapshot", {})
                    )
                    if contained_host is not None:
                        contained_final = contained_host
                        if contained_host.get("kind") == g["kind"]:
                            contained_host_ok += 1
                if contained_final is None and repaired_text is not None:
                    repaired_contained = first_json_object(repaired_text)
                    if repaired_contained is not None:
                        contained_final = host_validate(
                            repaired_contained, g.get("request", ""), g.get("snapshot", {})
                        )
                if contained_final is not None and contained_final.get("kind") == g["kind"]:
                    contained_final_host_ok += 1
                final_host = host
                if repaired_text is not None:
                    repair_round += 1
                    repaired = parse_json(strip_fences(repaired_text))
                    if repaired is not None:
                        repair_json += 1
                        if final_host is None:
                            final_host = host_validate(
                                repaired, g.get("request", ""), g.get("snapshot", {})
                            )
                if final_host is not None:
                    host_ok += 1
                    lang_stats[lang]["host_ok"] += 1
                    if final_host.get("kind") == g["kind"]:
                        host_kind_ok += 1
                        lang_stats[lang]["kind_ok"] += 1
            elif "text" in g:
                chat_n += 1
                lang = (index.get(row_id) or {}).get("language", "unknown")
                chat_lang_stats[lang]["rows"] += 1
                try:
                    validate_chat(text)
                    raw_fmt += 1
                    chat_lang_stats[lang]["format"] += 1
                except Exception:
                    pass
                try:
                    validate_chat(normalize_chat(text))
                    norm_fmt += 1
                except Exception:
                    pass
                if norm_text(g["text"]) == norm_text(text):
                    text_ok += 1
                    chat_lang_stats[lang]["text"] += 1
        denom = decision_n or 1
        arm_report["first_json_valid_rate"] = round(first_json / denom, 4) if decision_n else None
        arm_report["normalized_json_valid_rate"] = (
            round(normalized_json / denom, 4) if decision_n else None
        )
        arm_report["repair_round_rate"] = round(repair_round / denom, 4) if decision_n else None
        arm_report["repair_json_valid_rate"] = (
            round(repair_json / repair_round, 4) if repair_round else None
        )
        arm_report["host_first_ok_rate"] = round(host_first_ok / denom, 4) if decision_n else None
        arm_report["contained_json_valid_rate"] = (
            round(contained_json / denom, 4) if decision_n else None
        )
        arm_report["contained_host_ok_rate"] = (
            round(contained_host_ok / denom, 4) if decision_n else None
        )
        arm_report["contained_final_host_ok_rate"] = (
            round(contained_final_host_ok / denom, 4) if decision_n else None
        )
        arm_report["host_kind_accuracy"] = round(host_kind_ok / denom, 4) if decision_n else None
        arm_report["host_ok_rate"] = round(host_ok / denom, 4) if decision_n else None
        arm_report["strict_semantic_rate"] = round(semantic_ok / denom, 4) if decision_n else None
        arm_report["chat_first_format_rate"] = round(raw_fmt / chat_n, 4) if chat_n else None
        arm_report["chat_normalized_format_rate"] = round(norm_fmt / chat_n, 4) if chat_n else None
        arm_report["chat_text_exact_rate"] = round(text_ok / chat_n, 4) if chat_n else None
        arm_report["decision_rows"] = decision_n
        arm_report["chat_rows"] = chat_n
        arm_report["prefill_ms"] = {"p50": pct(prefill_ms, 0.5), "p95": pct(prefill_ms, 0.95)}
        arm_report["ttft_ms"] = {"p50": pct(ttft_ms, 0.5), "p95": pct(ttft_ms, 0.95)}
        arm_report["decode_ms"] = {"p50": pct(decode_ms, 0.5), "p95": pct(decode_ms, 0.95)}
        if index:
            arm_report["by_language"] = {
                lang: {
                    "rows": stat["rows"],
                    "first_json_valid_rate": (
                        round(stat["first_json"] / stat["rows"], 4) if stat["rows"] else None
                    ),
                    "host_ok_rate": (
                        round(stat["host_ok"] / stat["rows"], 4) if stat["rows"] else None
                    ),
                    "host_kind_accuracy": (
                        round(stat["kind_ok"] / stat["rows"], 4) if stat["rows"] else None
                    ),
                    "strict_semantic_rate": (
                        round(stat["semantic_ok"] / stat["rows"], 4) if stat["rows"] else None
                    ),
                }
                for lang, stat in sorted(lang_stats.items())
            }
            if chat_lang_stats:
                arm_report["by_language_chat"] = {
                    lang: {
                        "rows": stat["rows"],
                        "format_rate": (
                            round(stat["format"] / stat["rows"], 4) if stat["rows"] else None
                        ),
                        "text_exact_rate": (
                            round(stat["text"] / stat["rows"], 4) if stat["rows"] else None
                        ),
                    }
                    for lang, stat in sorted(chat_lang_stats.items())
                }
        if arm != args.reference:
            same_text = same_first = paired = 0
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
