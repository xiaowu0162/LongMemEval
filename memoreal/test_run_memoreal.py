"""Offline adapter checks; all HTTP, MCP JSON-RPC, and reader calls are mocked.

Run with `python -m pytest memoreal/test_run_memoreal.py -q`.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import run_memoreal as R  # noqa: E402


class _Resp:
    def __init__(
        self,
        status: int,
        body: dict[str, Any] | None = None,
        location: str | None = None,
    ) -> None:
        self.status_code = status
        self._body = body if body is not None else {}
        self.headers = {"location": location} if location else {}

    def json(self) -> dict[str, Any]:
        return self._body

    def raise_for_status(self) -> None:
        if not 200 <= self.status_code < 300:
            raise httpx.HTTPStatusError("err", request=None, response=None)


class _Client:
    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls = 0
        self.requests: list[tuple[str, Any, Any]] = []

    async def post(self, url: str, json: Any = None, headers: Any = None, **_kw: Any) -> Any:
        self.calls += 1
        self.requests.append((url, json, headers))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _s(*_a: Any, **_k: Any) -> None:
        return None

    monkeypatch.setattr(R.asyncio, "sleep", _s)


def test_pct_maps_q_to_min_and_max() -> None:
    xs = [float(x) for x in range(20)]
    assert R._pct(xs, 0.0) == 0.0
    assert R._pct(xs, 1.0) == 19.0


def test_pct_p95_is_not_the_max() -> None:
    xs = [float(x) for x in range(20)]
    assert R._pct(xs, 0.95) == 18.0


def test_pct_empty_is_zero() -> None:
    assert R._pct([], 0.5) == 0.0


def test_normalize_v1_url_avoids_duplicate_suffix() -> None:
    assert R._normalize_v1_url("http://127.0.0.1:3000") == "http://127.0.0.1:3000/v1"
    assert R._normalize_v1_url("http://127.0.0.1:3000/v1/") == "http://127.0.0.1:3000/v1"
    with pytest.raises(ValueError):
        R._normalize_v1_url("")


def test_make_namespace_isolates_questions_and_rejects_org_prefix() -> None:
    ns1 = R._make_namespace("q1")
    ns2 = R._make_namespace("q1")
    assert ns1 != ns2
    assert ns1.startswith("lme-q1-")
    with pytest.raises(ValueError, match="org:"):
        R._make_namespace("q1", prefix="org:tenant")


def test_post_2xx_returns_json() -> None:
    c = _Client([_Resp(200, {"ok": True})])
    assert asyncio.run(R._post(c, "http://memoreal/v1/op", {"q": 1}, "tok")) == {"ok": True}
    assert c.calls == 1


def test_post_retries_5xx_429_and_network_errors() -> None:
    c = _Client([_Resp(503), _Resp(429), httpx.ConnectError("blip"), _Resp(200, {"ok": 1})])
    assert asyncio.run(R._post(c, "http://memoreal/v1/op", {"q": 1}, "tok", retries=4)) == {"ok": 1}
    assert c.calls == 4


def test_post_non_429_4xx_raises_without_retry() -> None:
    c = _Client([_Resp(401)])
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(R._post(c, "http://memoreal/v1/op", {"q": 1}, "tok"))
    assert c.calls == 1


def test_post_3xx_raises_explicit_redirect_error() -> None:
    c = _Client([_Resp(302, location="https://other.invalid/v1")])
    with pytest.raises(RuntimeError, match="redirect"):
        asyncio.run(R._post(c, "http://memoreal/v1/op", {"q": 1}, "tok"))
    assert c.calls == 1


def test_post_rejects_retries_below_one() -> None:
    c = _Client([_Resp(200)])
    with pytest.raises(ValueError):
        asyncio.run(R._post(c, "http://memoreal/v1/op", {"q": 1}, "tok", retries=0))
    assert c.calls == 0


def test_mcp_call_parses_structured_and_text_content_and_errors() -> None:
    c1 = _Client([_Resp(200, {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"encoded": 3}}})])
    assert asyncio.run(R._mcp_call(c1, "http://m/v1", "batch_encode", {"memories": []}, "tok")) == {"encoded": 3}

    c2 = _Client([
        _Resp(200, {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": '{"results": [{"score": 0.9}]}'}]}})
    ])
    assert asyncio.run(R._mcp_call(c2, "http://m/v1", "recall_memories", {"namespace": "n", "query": "q"}, "tok")) == {
        "results": [{"score": 0.9}]
    }

    c3 = _Client([_Resp(200, {"jsonrpc": "2.0", "id": 1, "error": {"code": -32003, "message": "denied"}})])
    with pytest.raises(RuntimeError, match="denied"):
        asyncio.run(R._mcp_call(c3, "http://m/v1", "recall_memories", {}, "tok"))


def test_build_memories_round_session_and_turn() -> None:
    item = {
        "haystack_dates": ["2023/04/10 (Mon) 17:50"],
        "haystack_session_ids": ["s1"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
                {"role": "user", "content": "Follow-up"},
            ]
        ],
    }
    assert len(R._build_memories(item, "session")) == 1
    assert len(R._build_memories(item, "round")) == 2
    assert len(R._build_memories(item, "turn")) == 3


def test_history_block_orders_oldest_first_and_handles_epoch_and_empty() -> None:
    hits = [
        {"memory": {"content": "NEW_FACT", "context": [["session_date", "2023-06-02"], ["raw_date", "2023/06/02"]]}},
        {"memory": {"content": "OLD_FACT", "context": [["session_date", "2023-05-01"], ["raw_date", "2023/05/01"]]}},
    ]
    out = R._history_block(hits)
    assert out.index("OLD_FACT") < out.index("NEW_FACT")
    assert "Session Date: unknown" in R._history_block(
        [{"memory": {"content": "x", "context": [["session_date", "1970-01-01T00:00:00"]]}}]
    )
    assert R._history_block([]) == "(no facts retrieved)"


def test_answer_caps_non_reasoning_and_leaves_reasoning_uncapped(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    async def fake_post(client: Any, url: str, body: dict[str, Any], key: str, **_kw: Any) -> dict[str, Any]:
        captured.append(body)
        return {"choices": [{"message": {"content": "step-by-step answer"}}]}

    monkeypatch.setattr(R, "_post", fake_post)
    ans = asyncio.run(R._answer(None, "q?", "hist", "2023/06/01", "gpt-4o", "sk"))  # type: ignore[arg-type]
    assert ans == "step-by-step answer"
    assert captured[0]["temperature"] == 0.0
    assert captured[0]["max_tokens"] == 800

    asyncio.run(R._answer(None, "q?", "hist", "2023/06/01", "o3-mini", "sk"))  # type: ignore[arg-type]
    assert "temperature" not in captured[1]
    assert "max_tokens" not in captured[1]


def test_fact_present_word_boundary() -> None:
    assert R._fact_present("4", "Counted 4 occurrences") is True
    assert R._fact_present("4", "Room 404") is False
    assert R._fact_present("Premier Silver", "Previous tier was Premier Silver.") is True


@pytest.mark.parametrize("transport", ["rest", "mcp"])
def test_run_item_isolated_namespace_and_batching(monkeypatch: pytest.MonkeyPatch, transport: str) -> None:
    calls: list[tuple[str, Any]] = []

    async def fake_post(client: Any, url: str, body: dict[str, Any], token: str, **_kw: Any) -> dict[str, Any]:
        calls.append((url, body))
        if url.endswith("/chat/completions"):
            return {"choices": [{"message": {"content": "Denver"}}]}
        if url.endswith("/v1/mcp"):
            name = body["params"]["name"]
            if name == "batch_encode":
                return {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"encoded": len(body["params"]["arguments"]["memories"])}}}
            return {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "structuredContent": {
                        "results": [
                            {
                                "memory": {
                                    "content": "user: Moved to Denver",
                                    "context": [["session_id", "s2"], ["session_date", "2023-05-10"]],
                                },
                                "score": 0.95,
                            }
                        ]
                    }
                },
            }
        if url.endswith("/v1/memories/batch"):
            return {"encoded": len(body["memories"])}
        assert url.endswith("/v1/memories/recall")
        return {
            "results": [
                {
                    "memory": {
                        "content": "user: Moved to Denver",
                        "context": [["session_id", "s2"], ["session_date", "2023-05-10"]],
                    },
                    "score": 0.95,
                }
            ]
        }

    monkeypatch.setattr(R, "_post", fake_post)
    item = {
        "question_id": "q_city",
        "question_type": "knowledge-update",
        "question": "Where do I live?",
        "answer": "Denver",
        "question_date": "2023/06/01",
        "haystack_dates": ["2023/01/01", "2023/05/10"],
        "haystack_session_ids": ["s1", "s2"],
        "haystack_sessions": [
            [{"role": "user", "content": "In Austin"}],
            [{"role": "user", "content": "Moved to Denver"}],
        ],
        "answer_session_ids": ["s2"],
    }
    res = asyncio.run(
        R._run_item(
            None,  # type: ignore[arg-type]
            "http://offline.invalid/v1",
            "mem_tok",
            item,
            ns_prefix="lme",
            granularity="session",
            batch_size=1,
            top_k=10,
            token_budget=4096,
            mode="recall",
            transport=transport,
            model="gpt-4o",
            openai_key="sk_tok",
            openai_base_url="https://api.openai.com/v1",
            item_sem=asyncio.Semaphore(1),
        )
    )
    assert res["hypothesis"] == "Denver"
    assert res["recalled"] is True
    assert res["all_covered"] is True
    assert res["fact_in_context"] is True
    assert len(calls) == 4


@pytest.mark.parametrize(
    "failed_ids, latency_fail",
    [({"q-fail"}, False), ({"q-ok", "q-fail"}, False), ({"q-fail"}, True)],
)
def test_main_preserves_failed_denominators_and_abstention_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failed_ids: set[str],
    latency_fail: bool,
) -> None:
    ds = tmp_path / "dataset.json"
    out_hyp = tmp_path / "hyp.jsonl"
    metrics_out = tmp_path / "metrics.json"
    with Path(ds).open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                [
                    {"question_id": "q-ok", "question_type": "single-session-user"},
                    {"question_id": "q-fail", "question_type": "single-session-user"},
                    {"question_id": "q-abs_abs", "question_type": "single-session-user"},
                ]
            )
        )
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")

    class _OfflineAsyncClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> "_OfflineAsyncClient":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def get(self, url: str, **_kw: Any) -> _Resp:
            assert url == "http://offline.invalid/v1/health"
            return _Resp(200, {"status": "ok"})

    async def fake_run_item(client: Any, v1_url: str, token: str, item: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        qid = item["question_id"]
        if qid in failed_ids:
            raise httpx.ConnectError("simulated failure")
        is_abs = "_abs" in qid
        return {
            "question_id": qid,
            "question_type": item["question_type"],
            "is_abstention": is_abs,
            "hypothesis": "unanswerable" if is_abs else "valid answer",
            "recalled": False if is_abs else True,
            "all_covered": False if is_abs else True,
            "fact_in_context": False if is_abs else True,
            "ctx_tokens": 64,
            "search_ms_loaded": 18.0,
            "n_hits": 2,
            "ns": f"lme-{qid}",
            "query": "Q?",
        }

    async def fake_search_once(*_a: Any, **_kw: Any) -> tuple[list[dict[str, Any]], str]:
        if latency_fail:
            raise httpx.ConnectError("latency error")
        return [], ""

    monkeypatch.setattr(R.httpx, "AsyncClient", _OfflineAsyncClient)
    monkeypatch.setattr(R, "_run_item", fake_run_item)
    monkeypatch.setattr(R, "_search_once", fake_search_once)

    rc = asyncio.run(
        R.main(
            [
                "--base-url",
                "http://offline.invalid",
                "--token",
                "mem_offline",
                "--dataset",
                str(ds),
                "--out",
                str(out_hyp),
                "--metrics-out",
                str(metrics_out),
                "--measure-latency",
            ]
        )
    )
    assert rc == 0
    with Path(out_hyp).open(encoding="utf-8") as hfh:
        rows = [json.loads(line) for line in hfh.read().splitlines()]
    assert len(rows) == 3
    by_id = {r["question_id"]: r["hypothesis"] for r in rows}
    assert by_id["q-fail"] == ""

    with Path(metrics_out).open(encoding="utf-8") as mfh:
        m = json.loads(mfh.read())
    assert m["n_questions"] == 3
    assert m["n_non_abstention"] == 2
    assert m["n_abstention"] == 1
    expected_non_abs_ok = 0 if "q-ok" in failed_ids else 1
    assert m["recall_session_native_pct"] == expected_non_abs_ok / 2 * 100
    eligible = 3 - len(failed_ids)
    assert m["latency_clean_eligible_n"] == eligible
    assert m["latency_clean_measured_n"] == (0 if latency_fail else eligible)
    out = capsys.readouterr()
    assert "simulated failure" in out.err
    assert "Now grade with the official evaluator:" in out.out


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--concurrency", "0"],
        ["--concurrency", "-1"],
        ["--top-k", "0"],
        ["--top-k", "101"],
        ["--batch-size", "1001"],
        ["--namespace-prefix", "org:secret"],
    ],
)
def test_main_rejects_invalid_arguments_before_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_args: list[str]
) -> None:
    ds = tmp_path / "d.json"
    with Path(ds).open("w", encoding="utf-8") as fh:
        fh.write("[]")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-key")
    health_called: list[bool] = []

    class _GuardClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        async def __aenter__(self) -> "_GuardClient":
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def get(self, *_a: Any, **_kw: Any) -> _Resp:
            health_called.append(True)
            return _Resp(200)

    monkeypatch.setattr(R.httpx, "AsyncClient", _GuardClient)
    with pytest.raises(SystemExit) as exc:
        asyncio.run(R.main(["--dataset", str(ds), *bad_args]))
    assert exc.value.code == 2
    assert not health_called
