"""Run a Memoreal memory service on LongMemEval conversation histories.

Indexing and retrieval use either Memoreal's v1 REST endpoints
(`/v1/memories/batch`, `/v1/memories/recall`, `/v1/memories/context`) or its
JSON-RPC 2.0 Streamable HTTP MCP endpoint (`/v1/mcp` tools `batch_encode`,
`recall_memories`, `build_context`).

Each question ingests its sessions into an isolated logical namespace, retrieves
ranked memories, answers with the unchanged Chain-of-Thought template from
`src/generation/run_generation.py`, and writes `question_id`/`hypothesis` JSONL
for grading with `src/evaluation/evaluate_qa.py`.

See `memoreal/README.md` for prerequisites, accounting details, and scope limits.
No benchmark score or bundled deployment is included here.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

_HAYSTACK_DATE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})")
_SAFE_NS = re.compile(r"[^A-Za-z0-9._-]+")

# Unchanged Chain-of-Thought reader template from src/generation/run_generation.py
# (retriever_type != "no-retrieval", merge_key_expansion_into_value="none", cot=True).
_ANSWER_PROMPT = (
    "I will give you several history chats between you and a user. Please "
    "answer the question based on the relevant chat history. Answer the "
    "question step by step: first extract all the relevant information, and "
    "then reason over the information to get the answer.\n\n\nHistory Chats:\n\n"
    "{history}\n\nCurrent Date: {date}\nQuestion: {question}\n"
    "Answer (step by step):"
)


def _normalize_v1_url(base_url: str) -> str:
    """Ensure base URL ends with `/v1` without duplicating `/v1`."""
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must not be empty")
    return cleaned if cleaned.endswith("/v1") else f"{cleaned}/v1"


def _iso(longmemeval_date: str) -> str:
    """`'2023/04/10 (Mon) 17:50'` -> `'2023-04-10'`; `''` if unparseable."""
    m = _HAYSTACK_DATE.match((longmemeval_date or "").strip())
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""


def _make_namespace(question_id: str, prefix: str = "lme") -> str:
    """Allocate a fresh per-question namespace; reject reserved `org:` prefixes."""
    raw_prefix = (prefix or "lme").strip()
    if re.search(r"(^|[:/])org:", raw_prefix, flags=re.IGNORECASE):
        raise ValueError("Reserved 'org:' prefix is not permitted in logical namespaces")
    safe_prefix = _SAFE_NS.sub("-", raw_prefix).strip("-") or "lme"
    safe_qid = _SAFE_NS.sub("-", str(question_id or "q")).strip("-")[:40] or "q"
    return f"{safe_prefix}-{safe_qid}-{uuid.uuid4().hex[:8]}"


def _pct(xs: list[float], q: float) -> float:
    """Select index `round((n - 1) * q)` from sorted samples; `0.0` when empty."""
    return float(xs[round((len(xs) - 1) * q)]) if xs else 0.0


def _load_records(path: Path) -> list[dict[str, Any]]:
    """Load a LongMemEval JSON array or JSONL dataset."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = fh.read().strip()
    if not raw:
        return []
    if raw.startswith("["):
        return list(json.loads(raw))
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


async def _post(
    client: httpx.AsyncClient,
    url: str,
    body: dict[str, Any],
    token: str,
    *,
    retries: int = 3,
) -> dict[str, Any]:
    """POST JSON with backoff on network errors, 429, and 5xx; fail fast on 3xx/4xx."""
    if retries < 1:
        raise ValueError(f"retries must be >= 1, got {retries}")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    org = os.environ.get("OPENAI_ORGANIZATION", "").strip()
    if org and "api.openai.com" in url:
        headers["OpenAI-Organization"] = org

    for attempt in range(retries):
        last_attempt = attempt == retries - 1
        try:
            resp = await client.post(url, json=body, headers=headers, timeout=120.0)
        except httpx.RequestError:
            if last_attempt:
                raise
            await asyncio.sleep(0.5 * (2**attempt))
            continue

        if 200 <= resp.status_code < 300:
            return resp.json()
        if 300 <= resp.status_code < 400:
            raise RuntimeError(
                f"{url} returned {resp.status_code} redirect to "
                f"{resp.headers.get('location', '?')}; point --base-url at the "
                "final endpoint (redirects are not followed on authenticated POST)."
            )
        if resp.status_code != 429 and resp.status_code < 500:
            resp.raise_for_status()
        if last_attempt:
            resp.raise_for_status()
        await asyncio.sleep(0.5 * (2**attempt))
    raise RuntimeError("unreachable")


async def _mcp_call(
    client: httpx.AsyncClient,
    v1_url: str,
    tool_name: str,
    arguments: dict[str, Any],
    token: str,
) -> dict[str, Any]:
    """Invoke a Memoreal MCP tool over JSON-RPC 2.0 Streamable HTTP (`POST /v1/mcp`)."""
    rpc_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    envelope = await _post(client, f"{v1_url}/mcp", rpc_body, token)
    if envelope.get("error"):
        err = envelope["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise RuntimeError(f"MCP {tool_name} failed: {msg}")
    result = envelope.get("result") or {}
    if isinstance(result.get("structuredContent"), dict):
        return result["structuredContent"]
    content = result.get("content") or []
    if content and isinstance(content[0], dict) and content[0].get("text"):
        return json.loads(content[0]["text"])
    return {}


def _build_memories(item: dict[str, Any], granularity: str) -> list[dict[str, Any]]:
    """Convert LongMemEval `haystack_sessions` into batch memory payloads."""
    if granularity not in {"round", "session", "turn"}:
        raise ValueError(f"Unsupported granularity: {granularity!r}")

    sessions = item.get("haystack_sessions") or []
    dates = item.get("haystack_dates") or []
    sids = item.get("haystack_session_ids") or []
    out: list[dict[str, Any]] = []

    for i, session in enumerate(sessions):
        if not session:
            continue
        raw_date = str(dates[i]) if i < len(dates) and dates[i] else ""
        iso_date = _iso(raw_date)
        sid = str(sids[i]) if i < len(sids) and sids[i] else ""
        date_label = raw_date or iso_date or "unknown"

        ctx: list[list[str]] = []
        if sid:
            ctx.append(["session_id", sid])
        if iso_date:
            ctx.append(["session_date", iso_date])
        if raw_date:
            ctx.append(["raw_date", raw_date])

        if granularity == "session":
            turns = [
                f"{t.get('role', 'user')}: {str(t.get('content', '')).strip()}"
                for t in session
                if str(t.get("content", "")).strip()
            ]
            if turns:
                out.append(
                    {
                        "content": f"[Session Date: {date_label}]\n" + "\n".join(turns),
                        "type": "episodic",
                        "salience": 0.7,
                        "context": list(ctx),
                    }
                )
        elif granularity == "round":
            j = 0
            while j < len(session):
                cur = session[j]
                role = str(cur.get("role", "user"))
                txt = str(cur.get("content", "")).strip()
                lines = [f"{role}: {txt}"] if txt else []
                if (
                    role == "user"
                    and j + 1 < len(session)
                    and str(session[j + 1].get("role", "")) == "assistant"
                ):
                    reply = str(session[j + 1].get("content", "")).strip()
                    if reply:
                        lines.append(f"assistant: {reply}")
                    step = 2
                else:
                    step = 1
                if lines:
                    out.append(
                        {
                            "content": f"[Session Date: {date_label}]\n" + "\n".join(lines),
                            "type": "episodic",
                            "salience": 0.7,
                            "context": [*ctx, ["turn_index", str(j)]],
                        }
                    )
                j += step
        else:
            for j, cur in enumerate(session):
                role = str(cur.get("role", "user"))
                txt = str(cur.get("content", "")).strip()
                if txt:
                    out.append(
                        {
                            "content": f"[Session Date: {date_label}] {role}: {txt}",
                            "type": "episodic",
                            "salience": 0.7,
                            "context": [*ctx, ["role", role], ["turn_index", str(j)]],
                        }
                    )
    return out


def _ctx_map(mem: dict[str, Any]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for entry in mem.get("context") or []:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            pairs[str(entry[0])] = str(entry[1])
    return pairs


def _history_block(hits: list[dict[str, Any]]) -> str:
    """Render retrieved memories oldest-first by session date."""
    if not hits:
        return "(no facts retrieved)"

    rows: list[tuple[str, int, str, str]] = []
    for idx, h in enumerate(hits):
        mem = h.get("memory") if isinstance(h.get("memory"), dict) else h
        cmap = _ctx_map(mem)
        iso_d = cmap.get("session_date", "")
        if iso_d.startswith("1970-01-01"):
            iso_d = ""
        raw_d = cmap.get("raw_date") or iso_d or "unknown"
        if raw_d.startswith("1970-01-01"):
            raw_d = "unknown"
        content = str(mem.get("content") or "").strip()
        rows.append((iso_d or "9999-99-99", idx, raw_d, content))

    rows.sort(key=lambda r: (r[0], r[1]))
    return "\n".join(
        f"### Session {i + 1}:\nSession Date: {raw_d}\nSession Content:\n{content}\n"
        for i, (_, _, raw_d, content) in enumerate(rows)
    )


def _fact_present(gold_raw: str, haystack_text: str) -> bool:
    """Diagnostic string check: word-boundary for short ASCII answers, substring otherwise."""
    gold = re.sub(r"\s+", " ", str(gold_raw or "").strip().lower())
    hay = re.sub(r"\s+", " ", str(haystack_text or "").lower())
    if not gold or not hay:
        return False
    if len(gold) <= 12 and re.match(r"^[a-z0-9 ._-]+$", gold):
        return (
            re.search(r"(?<![a-z0-9])" + re.escape(gold) + r"(?![a-z0-9])", hay)
            is not None
        )
    return gold in hay


async def _answer(
    client: httpx.AsyncClient,
    question: str,
    history_text: str,
    question_date: str,
    model: str,
    api_key: str,
    openai_base_url: str = "https://api.openai.com/v1",
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": _ANSWER_PROMPT.format(
                    history=history_text,
                    date=question_date or "unknown",
                    question=question,
                ),
            }
        ],
    }
    if not re.match(r"^(gpt-5|o[1-9])", model):
        body["temperature"] = 0.0
        body["max_tokens"] = 800
    chat_url = openai_base_url.rstrip("/") + "/chat/completions"
    data = await _post(client, chat_url, body, api_key)
    return str(data["choices"][0]["message"]["content"] or "").strip()


async def _search_once(
    client: httpx.AsyncClient,
    v1_url: str,
    token: str,
    *,
    namespace: str,
    query: str,
    top_k: int,
    token_budget: int,
    mode: str,
    transport: str,
) -> tuple[list[dict[str, Any]], str]:
    """Execute one recall or context lookup in the given namespace."""
    if transport == "mcp":
        if mode == "context":
            resp = await _mcp_call(
                client,
                v1_url,
                "build_context",
                {"namespace": namespace, "query": query, "token_budget": token_budget},
                token,
            )
            return [], str(resp.get("context") or "")
        resp = await _mcp_call(
            client,
            v1_url,
            "recall_memories",
            {"namespace": namespace, "query": query, "token_budget": token_budget},
            token,
        )
        return list(resp.get("results") or [])[:top_k], ""

    if mode == "context":
        resp = await _post(
            client,
            f"{v1_url}/memories/context",
            {"namespace": namespace, "query": query, "token_budget": token_budget},
            token,
        )
        return [], str(resp.get("context") or "")

    resp = await _post(
        client,
        f"{v1_url}/memories/recall",
        {"namespace": namespace, "query": query, "limit": min(100, top_k)},
        token,
    )
    return list(resp.get("results") or [])[:top_k], ""


async def _run_item(
    client: httpx.AsyncClient,
    v1_url: str,
    token: str,
    item: dict[str, Any],
    *,
    ns_prefix: str,
    granularity: str,
    batch_size: int,
    top_k: int,
    token_budget: int,
    mode: str,
    transport: str,
    model: str,
    openai_key: str,
    openai_base_url: str,
    item_sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with item_sem:
        qid = str(item["question_id"])
        ns = _make_namespace(qid, prefix=ns_prefix)
        memories = _build_memories(item, granularity=granularity)

        for start in range(0, len(memories), batch_size):
            chunk = memories[start : start + batch_size]
            if transport == "mcp":
                await _mcp_call(
                    client,
                    v1_url,
                    "batch_encode",
                    {"namespace": ns, "memories": chunk},
                    token,
                )
            else:
                await _post(
                    client,
                    f"{v1_url}/memories/batch",
                    {"namespace": ns, "memories": chunk},
                    token,
                )

        query = str(item["question"])
        t0 = time.perf_counter()
        hits, context_str = await _search_once(
            client,
            v1_url,
            token,
            namespace=ns,
            query=query,
            top_k=top_k,
            token_budget=token_budget,
            mode=mode,
            transport=transport,
        )
        search_ms = (time.perf_counter() - t0) * 1000.0

        answer_sessions = {
            str(s) for s in (item.get("answer_session_ids") or []) if s
        }
        retrieved_sessions: set[str] = set()
        for h in hits[:top_k]:
            mem = h.get("memory") if isinstance(h.get("memory"), dict) else h
            sid = _ctx_map(mem).get("session_id", "")
            if sid:
                retrieved_sessions.add(sid)

        recalled = bool(answer_sessions & retrieved_sessions) if answer_sessions else False
        all_covered = bool(answer_sessions) and (answer_sessions <= retrieved_sessions)

        rendered_history = (
            context_str or "(no facts retrieved)"
            if mode == "context"
            else _history_block(hits)
        )
        fact_in_context = _fact_present(str(item.get("answer", "")), rendered_history)
        ctx_tokens = len(rendered_history) // 4

        hypothesis = await _answer(
            client,
            query,
            rendered_history,
            str(item.get("question_date", "")),
            model,
            openai_key,
            openai_base_url=openai_base_url,
        )
        return {
            "question_id": qid,
            "question_type": str(item.get("question_type", "")),
            "is_abstention": "_abs" in qid,
            "hypothesis": hypothesis,
            "recalled": recalled,
            "all_covered": all_covered,
            "fact_in_context": fact_in_context,
            "ctx_tokens": ctx_tokens,
            "search_ms_loaded": round(search_ms, 1),
            "n_hits": len(hits),
            "ns": ns,
            "query": query,
        }


async def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base-url",
        default=os.environ.get("MEMOREAL_API_URL", "http://127.0.0.1:3000/v1"),
        help="Memoreal service URL (accepts root URL or /v1 URL)",
    )
    p.add_argument(
        "--token",
        default=os.environ.get("MEMOREAL_API_KEY", ""),
        help="Memoreal bearer API key",
    )
    p.add_argument("--dataset", default="data/longmemeval_s_cleaned.json")
    p.add_argument(
        "--out",
        default="memoreal/memoreal_hyp.jsonl",
        help="hypotheses JSONL output path for evaluate_qa.py",
    )
    p.add_argument("--limit", type=int, default=0, help="cap questions (0 = all)")
    p.add_argument(
        "--shuffle",
        action="store_true",
        help="shuffle deterministically via --seed before --limit",
    )
    p.add_argument("--seed", type=int, default=42, help="shuffle seed")
    p.add_argument(
        "--question-type",
        default="",
        help="comma-separated question_type filter applied before --shuffle/--limit",
    )
    p.add_argument("--top-k", type=int, default=20, help="recall limit (1..100)")
    p.add_argument(
        "--token-budget",
        type=int,
        default=4096,
        help="token budget when --mode=context (default: 4096)",
    )
    p.add_argument(
        "--mode",
        choices=["recall", "context"],
        default="recall",
        help="query ranked memories (recall) or formatted context block (context)",
    )
    p.add_argument(
        "--transport",
        choices=["rest", "mcp"],
        default="rest",
        help="wire protocol: v1 REST endpoints (rest) or JSON-RPC 2.0 /v1/mcp (mcp)",
    )
    p.add_argument(
        "--granularity",
        choices=["round", "session", "turn"],
        default="round",
        help="ingestion chunking granularity (default: round)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=250,
        help="max memories per batch write request (1..1000)",
    )
    p.add_argument("--concurrency", type=int, default=4, help="questions in flight")
    p.add_argument(
        "--namespace-prefix",
        default="lme",
        help="per-question logical namespace prefix (must not contain org:)",
    )
    p.add_argument("--answer-model", default="gpt-4o", help="reader model")
    p.add_argument(
        "--openai-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible reader base URL",
    )
    p.add_argument(
        "--measure-latency",
        action="store_true",
        help="repeat eligible recalls sequentially after this run's ingestion",
    )
    p.add_argument(
        "--metrics-out",
        default="",
        help="optional path to write recall/latency/context metrics JSON",
    )
    args = p.parse_args(argv)

    if args.concurrency < 1:
        p.error("--concurrency must be at least 1")
    if args.top_k < 1 or args.top_k > 100:
        p.error("--top-k must be between 1 and 100")
    if args.batch_size < 1 or args.batch_size > 1000:
        p.error("--batch-size must be between 1 and 1000")
    try:
        _make_namespace("probe", prefix=args.namespace_prefix)
    except ValueError as exc:
        p.error(str(exc))

    v1_url = _normalize_v1_url(args.base_url)
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not openai_key:
        print("OPENAI_API_KEY is required (reader model).", file=sys.stderr)
        return 2

    ds_path = Path(args.dataset)
    if not ds_path.exists():
        print(
            f"missing dataset: {ds_path}\n  wget https://huggingface.co/datasets/"
            "xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json "
            f"-O {ds_path}",
            file=sys.stderr,
        )
        return 2

    dataset = _load_records(ds_path)
    if args.question_type:
        wanted = {t.strip() for t in args.question_type.split(",") if t.strip()}
        dataset = [d for d in dataset if str(d.get("question_type", "")) in wanted]
    if args.shuffle:
        random.Random(args.seed).shuffle(dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    print(
        f"memoreal-longmemeval: {len(dataset)} questions, transport={args.transport}, "
        f"mode={args.mode}, granularity={args.granularity}, top_k={args.top_k}, "
        f"model={args.answer_model}",
        flush=True,
    )

    item_sem = asyncio.Semaphore(args.concurrency)
    ordered: list[dict[str, Any] | None] = [None] * len(dataset)

    async with httpx.AsyncClient(timeout=120.0) as client:
        h_headers = {"Authorization": f"Bearer {args.token}"} if args.token else {}
        h = await client.get(f"{v1_url}/health", headers=h_headers, timeout=10.0)
        if h.status_code != 200:
            print(f"Memoreal server unhealthy: {h.status_code}", file=sys.stderr)
            return 2

        async def runner(idx: int, item: dict[str, Any]) -> None:
            qid = str(item.get("question_id", ""))
            qtype = str(item.get("question_type", "unknown"))
            try:
                r = await _run_item(
                    client,
                    v1_url,
                    args.token,
                    item,
                    ns_prefix=args.namespace_prefix,
                    granularity=args.granularity,
                    batch_size=args.batch_size,
                    top_k=args.top_k,
                    token_budget=args.token_budget,
                    mode=args.mode,
                    transport=args.transport,
                    model=args.answer_model,
                    openai_key=openai_key,
                    openai_base_url=args.openai_base_url,
                    item_sem=item_sem,
                )
                ordered[idx] = r
                print(
                    f"  {'✓' if r['recalled'] else '·'} {r['question_id']} [{r['question_type']}]",
                    flush=True,
                )
            except (httpx.HTTPError, KeyError, RuntimeError) as exc:
                print(f"  ! {qid or '?'} ERROR: {exc}", file=sys.stderr, flush=True)
                ordered[idx] = {
                    "question_id": qid,
                    "question_type": qtype,
                    "is_abstention": "_abs" in qid,
                    "hypothesis": "",
                    "recalled": False,
                    "all_covered": False,
                    "fact_in_context": False,
                    "ctx_tokens": 0,
                }

        await asyncio.gather(*(runner(i, it) for i, it in enumerate(dataset)))
        results = [r for r in ordered if r is not None]

        eligible_latency = [r for r in results if r.get("ns") and r.get("query")]
        clean: list[float] = []
        clean_attempted = 0
        if args.measure_latency and eligible_latency:
            print(
                f"\nmeasuring sequential post-ingestion latency over {len(eligible_latency)} eligible questions...",
                flush=True,
            )
            for r in eligible_latency:
                clean_attempted += 1
                t0 = time.perf_counter()
                try:
                    await _search_once(
                        client,
                        v1_url,
                        args.token,
                        namespace=r["ns"],
                        query=r["query"],
                        top_k=args.top_k,
                        token_budget=args.token_budget,
                        mode=args.mode,
                        transport=args.transport,
                    )
                except (httpx.HTTPError, RuntimeError):
                    continue
                clean.append((time.perf_counter() - t0) * 1000.0)
            clean.sort()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(
                json.dumps(
                    {"question_id": r["question_id"], "hypothesis": r["hypothesis"]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    non_abs = [r for r in results if not r.get("is_abstention")]
    by_type: dict[str, list[bool]] = defaultdict(list)
    for r in non_abs:
        by_type[r["question_type"]].append(bool(r["recalled"]))
    print(f"\nrecall@{args.top_k} by question_type (abstention-excluded):")
    for qt in sorted(by_type):
        v = by_type[qt]
        print(f"  {qt:28} {sum(v)}/{len(v)} ({sum(v) / len(v) * 100:.1f}%)")
    if non_abs:
        tot_na = [bool(r["recalled"]) for r in non_abs]
        print(
            f"  {'OVERALL (non-abstention)':28} {sum(tot_na)}/{len(tot_na)} "
            f"({sum(tot_na) / len(tot_na) * 100:.1f}%)"
        )

    ld = sorted(
        float(r["search_ms_loaded"])
        for r in results
        if r.get("search_ms_loaded") is not None
    )
    if ld:
        print(
            f"\nIn-run search latency (concurrent): p50 {_pct(ld, 0.5):.0f}ms  "
            f"p95 {_pct(ld, 0.95):.0f}ms (measured {len(ld)}, skipped {len(results) - len(ld)})"
        )
    if args.measure_latency:
        if clean:
            print(
                f"Post-ingestion sequential latency: p50 {_pct(clean, 0.5):.0f}ms  "
                f"p95 {_pct(clean, 0.95):.0f}ms  min {clean[0]:.0f}ms"
            )
        print(
            f"Post-ingestion latency counts: eligible {len(eligible_latency)}, "
            f"attempted {clean_attempted}, measured {len(clean)}, "
            f"skipped {len(results) - len(eligible_latency)}, "
            f"failed {clean_attempted - len(clean)}"
        )

    if args.metrics_out and results:
        n = len(results)
        n_na = len(non_abs)
        toks = sorted(int(r.get("ctx_tokens", 0)) for r in results)
        metrics = {
            "n_questions": n,
            "n_non_abstention": n_na,
            "n_abstention": n - n_na,
            "transport": args.transport,
            "mode": args.mode,
            "granularity": args.granularity,
            "top_k": args.top_k,
            "answer_model": args.answer_model,
            "recall_session_native_pct": round(
                sum(bool(r["recalled"]) for r in non_abs) / n_na * 100, 1
            )
            if n_na
            else None,
            "recall_allsession_native_pct": round(
                sum(bool(r.get("all_covered")) for r in non_abs) / n_na * 100, 1
            )
            if n_na
            else None,
            "recall_session_all_pct": round(
                sum(bool(r["recalled"]) for r in results) / n * 100, 1
            ),
            "recall_fact_all_pct": round(
                sum(bool(r.get("fact_in_context")) for r in results) / n * 100, 1
            ),
            "ctx_tokens_median": int(_pct([float(x) for x in toks], 0.5)),
            "ctx_tokens_mean": round(sum(toks) / n),
            "latency_loaded_p50_ms": round(_pct(ld, 0.5)) if ld else None,
            "latency_loaded_p95_ms": round(_pct(ld, 0.95)) if ld else None,
            "latency_loaded_measured_n": len(ld),
            "latency_loaded_skipped_n": n - len(ld),
            "latency_clean_p50_ms": round(_pct(clean, 0.5)) if clean else None,
            "latency_clean_p95_ms": round(_pct(clean, 0.95)) if clean else None,
            "latency_clean_eligible_n": len(eligible_latency) if args.measure_latency else None,
            "latency_clean_attempted_n": clean_attempted if args.measure_latency else None,
            "latency_clean_measured_n": len(clean) if args.measure_latency else None,
            "latency_clean_skipped_n": n - len(eligible_latency) if args.measure_latency else None,
            "latency_clean_failed_n": clean_attempted - len(clean) if args.measure_latency else None,
        }
        mpath = Path(args.metrics_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        with Path(mpath).open("w", encoding="utf-8") as mfh:
            mfh.write(json.dumps(metrics, indent=2) + "\n")

    print(
        f"\nwrote {out_path}\nNow grade with the official evaluator:\n"
        f"  python src/evaluation/evaluate_qa.py gpt-4o {out_path} {args.dataset}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
