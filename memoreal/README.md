# Evaluate a Memoreal memory service with LongMemEval

This optional adapter feeds LongMemEval conversation histories into a
[Memoreal](https://memoreal.kolivri.com/docs) memory service over either its v1
REST interface or its JSON-RPC 2.0 Streamable HTTP MCP interface, and writes
the native `question_id`/`hypothesis` JSONL format. Grade that file with the
unchanged `src/evaluation/evaluate_qa.py`. No shared evaluator or baseline file
is modified.

## Treatment and outputs

Session ingestion (`POST /v1/memories/batch` or MCP `batch_encode`) stores
dated conversation rounds, sessions, or turns synchronously in an isolated
per-question namespace (`lme-<qid>-<rand>`) without server-side LLM extraction
queues. Retrieval uses either `POST /v1/memories/recall` (MCP
`recall_memories`) for ranked memory records or `POST /v1/memories/context`
(MCP `build_context`) for a token-budgeted `<memory_context>` block.

The reader uses the unchanged Chain-of-Thought prompt template from
`src/generation/run_generation.py` (`retriever_type != "no-retrieval"`,
`merge_key_expansion_into_value="none"`, `cot=True`). For non-reasoning models
it sets `temperature=0.0` and `max_tokens=800`; for `gpt-5` and `o[1-9]`
reasoning models it leaves `temperature` and `max_tokens` unset.

The script prints:
- Abstention-excluding session `recall@k` (`_abs` question IDs skipped,
  matching the upstream retrieval convention in `README.md`) and multi-hop
  all-evidence-session coverage.
- All-question coverage and a string-level answer-presence diagnostic over the
  rendered reader context (distinct from judged QA accuracy).
- Context character/token estimates (`len(context) // 4`), which estimate
  retrieved history length only rather than billed provider tokens.

The adapter does not emit `retrieval_results` logs for `run_generation.py` or
`print_retrieval_metrics.py`, and no empirical benchmark results are bundled
here.

## Prerequisites

- Follow the upstream [evaluation-only environment](../README.md#evaluation-only)
  and [dataset setup](../README.md#data) instructions.
- Install the adapter HTTP dependency with
  `python -m pip install -r memoreal/requirements.txt`. Its `httpx` version
  range preserves compatibility with the pinned `openai==1.35.1` client in
  `requirements-lite.txt`.
- Point `--base-url` at an isolated local or hosted Memoreal `/v1` endpoint and
  supply `MEMOREAL_API_KEY` (when authentication is enabled) plus
  `OPENAI_API_KEY` for the reader and official evaluator. Reader and judge
  calls incur provider charges; offline unit tests make no network or provider
  requests.

## Generate hypotheses and grade

From the repository root:

```bash
python memoreal/run_memoreal.py \
  --base-url http://127.0.0.1:3000/v1 \
  --dataset data/longmemeval_s_cleaned.json \
  --out memoreal/memoreal_hyp.jsonl \
  --limit 40 --shuffle

python src/evaluation/evaluate_qa.py \
  gpt-4o memoreal/memoreal_hyp.jsonl data/longmemeval_s_cleaned.json
```

To exercise the Streamable HTTP MCP transport (`POST /v1/mcp` JSON-RPC 2.0
`tools/call`) instead of REST endpoints, pass `--transport mcp`. Omit `--limit`
only when running a full 500-question evaluation. Question namespaces persist
on the target deployment for the optional post-ingestion latency pass; use a
dedicated test workspace and clean up test namespaces afterward.

## Completion and accounting

Each question allocates a fresh `lme-<qid>-<rand>` logical namespace (and
rejects reserved `org:` prefixes) so concurrent questions and optional latency
replays stay isolated within that question's namespace.

Handled HTTP, JSON-RPC, or key errors record an empty hypothesis (`""`) and
`False` recall flags so failed questions remain in the QA and retrieval
denominators rather than silently shrinking the evaluated population.

In-run recall latency reflects concurrent question execution. Passing
`--measure-latency` repeats eligible recalls sequentially after this harness's
ingestion completes, reporting `eligible`, `attempted`, `measured`, `skipped`,
and `failed` counts alongside `p50`/`p95` (`round((n - 1) * q)` over sorted
samples). Sequential client replay does not guarantee server-wide quiescence if
other clients share the deployment.

## Offline checks

Install `pytest` separately and run the offline test suite:

```bash
python -m pip install pytest
python -m pytest memoreal/test_run_memoreal.py -q
```

All HTTP, MCP JSON-RPC, and reader requests are mocked; no server, credentials,
or dataset files are required.
