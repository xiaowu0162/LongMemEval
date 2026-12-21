# Omega Memory (`@future-agi/omega-memory`) LongMemEval Evaluation Adapter (Self-Reported)

Minimal evaluation adapter for running [`@future-agi/omega-memory`](https://www.npmjs.com/package/@future-agi/omega-memory) + [`@future-agi/omega-core`](https://www.npmjs.com/package/@future-agi/omega-core) (exact pinned `1.9.0`) on [LongMemEval](https://github.com/xiaowu0162/LongMemEval).

> **Provenance, Patch & Reproducibility Notice:**
> - **Results tables stripped pending pinned direct-API rerun:** Earlier internal runs evaluated the private workspace build `future-agi/omega @ dc8b5dda` (`v1.6.0+50`, `packages/memory`, NOT the shipped npm package) plus a 5-file patch (`d81fe1b7`), used an external `selector_model` step not yet wired into `run_omega_longmemeval.mjs`, and routed `claude-opus-5-5` through local `CLIProxyAPI v8.0.67` (where wire capture confirmed default `auto` Claude OAuth cloaking prepends an `x-anthropic-billing-header` block, `"You are Claude Code, Anthropic's official CLI for Claude."`, and a `<system-reminder>` `currentDate` block). Any cost figures from proxy-routed runs are **list-price equivalents**, not direct vendor invoices.
> - Reproducible benchmark scores will only be reported after wiring the selector into this adapter with exact pinned versions and running `VAL-400` on direct vendor APIs with a same-model baseline and public prediction/judge JSONLs.

## Usage

```bash
cd adapters/omega-memory && npm install && \
OPENAI_API_KEY="$OPENAI_API_KEY" \
node ./run_omega_longmemeval.mjs \
  --data ../../data/longmemeval_s_cleaned.json \
  --out ./omega_lme_s_preds.jsonl \
  --model claude-opus-5-5 \
  --embedding-model text-embedding-3-small \
  --concurrency 8
```

> Use `--base-url` (or `OPENAI_BASE_URL`) and `--embedding-base-url` (or `OPENAI_EMBEDDING_BASE_URL` / `OPENAI_EMBEDDING_API_KEY`) to target a direct OpenAI-compatible inference endpoint.

## Evaluation

Score the generated JSONL with LongMemEval's `gpt-4o-2024-08-06` judge:

```bash
cd ../../src/evaluation
python3 evaluate_qa.py gpt-4o ../../adapters/omega-memory/omega_lme_s_preds.jsonl ../../data/longmemeval_s_cleaned.json
python3 print_qa_metrics.py gpt-4o ../../adapters/omega-memory/omega_lme_s_preds.jsonl.log ../../data/longmemeval_s_cleaned.json
```

## Architecture Notes

- Ingests each LongMemEval history session verbatim via `ingestMemoryConversation` into `InMemoryMemoryStore({ embedder })`.
- Runs the agent via `createOmega({ providers, memory: store, agents: [{ memory: { enabled: true, scopes: ["user"] } }] })` with `RUNTIME_DEFAULT_RECALL`.
- Passes `currentDate` from `question_date` on `app.run(...)` so temporal reasoning resolves relative dates against the benchmark question date.
- Checkpoints each completed question to JSONL so interrupted runs resume automatically.
