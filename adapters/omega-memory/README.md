# Omega Memory (`@future-agi/omega-memory`) LongMemEval Adapter

Minimal, zero-custom-flag adapter for evaluating the default shipped [`@future-agi/omega-memory`](https://www.npmjs.com/package/@future-agi/omega-memory) + [`@future-agi/omega-core`](https://www.npmjs.com/package/@future-agi/omega-core) memory runtime on [LongMemEval](https://github.com/xiaowu0162/LongMemEval).

## One-Command Reproduction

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

> Use `--base-url` (or `OPENAI_BASE_URL`) and `--embedding-base-url` (or `OPENAI_EMBEDDING_BASE_URL` / `OPENAI_EMBEDDING_API_KEY`) to target any OpenAI-compatible inference endpoint (OpenAI, OpenRouter, Anthropic-compatible proxy, or local vLLM).

## Official Evaluation

Evaluate the generated JSONL with LongMemEval's unmodified official `gpt-4o-2024-08-06` judge:

```bash
cd ../../src/evaluation
python3 evaluate_qa.py gpt-4o ../../adapters/omega-memory/omega_lme_s_preds.jsonl ../../data/longmemeval_s_cleaned.json
python3 print_qa_metrics.py gpt-4o ../../adapters/omega-memory/omega_lme_s_preds.jsonl.log ../../data/longmemeval_s_cleaned.json
```

## Architecture Notes

- Ingests each LongMemEval history session verbatim via `ingestMemoryConversation` into `InMemoryMemoryStore({ embedder })`.
- Runs the agent via `createOmega({ providers, memory: store, agents: [{ memory: { enabled: true, scopes: ["user"] } }] })` with default `RUNTIME_DEFAULT_RECALL` and answer-time memory selection.
- Passes `currentDate` from `question_date` on `app.run(...)` so temporal reasoning resolves relative dates against the benchmark question date.
- Checkpoints each completed question to JSONL so interrupted runs resume automatically.
