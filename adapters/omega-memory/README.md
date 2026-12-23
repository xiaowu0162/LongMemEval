# Omega Memory (`@future-agi/omega-memory`) LongMemEval Evaluation Adapter (Self-Reported)

Unified evaluation adapter for running [`@future-agi/omega-memory`](https://www.npmjs.com/package/@future-agi/omega-memory) + [`@future-agi/omega-core`](https://www.npmjs.com/package/@future-agi/omega-core) (exact pinned `1.9.0`) and a same-model Hybrid-RAG baseline on [LongMemEval](https://github.com/xiaowu0162/LongMemEval).

Requires **Node.js `>=22.18.0`** (as required by `@future-agi/omega-core@1.9.0`).

## Usage

### Omega Memory (`--mode omega`)

```bash
cd adapters/omega-memory && npm ci && \
OPENAI_API_KEY="$OPENAI_API_KEY" \
OPENAI_BASE_URL="https://openrouter.ai/api/v1" \
OPENAI_EMBEDDING_API_KEY="$OPENAI_API_KEY" \
OPENAI_EMBEDDING_BASE_URL="https://openrouter.ai/api/v1" \
node ./run_omega_longmemeval.mjs \
  --mode omega \
  --data ../../data/longmemeval_s_cleaned.json \
  --out ./omega_lme_s_preds.jsonl \
  --model anthropic/claude-opus-5.6 \
  --selector-model anthropic/claude-opus-5.6 \
  --selector-timeout-ms 90000 \
  --embedding-model openai/text-embedding-3-small \
  --concurrency 5
```

### Same-Model Hybrid-RAG Baseline (`--mode hybrid-rag`)

```bash
OPENAI_API_KEY="$OPENAI_API_KEY" \
OPENAI_BASE_URL="https://openrouter.ai/api/v1" \
OPENAI_EMBEDDING_API_KEY="$OPENAI_API_KEY" \
OPENAI_EMBEDDING_BASE_URL="https://openrouter.ai/api/v1" \
node ./run_omega_longmemeval.mjs \
  --mode hybrid-rag \
  --data ../../data/longmemeval_s_cleaned.json \
  --out ./hybrid_lme_s_preds.jsonl \
  --model anthropic/claude-opus-5.6 \
  --top-k 32 \
  --embedding-model openai/text-embedding-3-small \
  --concurrency 5
```

## Evaluation

Score predictions with LongMemEval's official `gpt-4o-2024-08-06` prompt (`src/evaluation/evaluate_qa.py`), or via the included OpenAI-compatible wrapper (`eval_lme_openrouter.py`):

```bash
OPENAI_API_KEY="$OPENROUTER_API_KEY" \
python3 ./eval_lme_openrouter.py ./omega_lme_s_preds.jsonl ../../data/longmemeval_s_cleaned.json 16
```

## Architecture & Provenance Notes

- **Omega arm (`--mode omega`):** Ingests each LongMemEval history session verbatim via `ingestMemoryConversation` into `InMemoryMemoryStore({ embedder, selector, writeGate: false })` with `createModelMemorySelector({ provider: selectorProvider, timeoutMs })`, then runs `createOmega({ providers, memory: store, agents: [{ memory: { enabled: true, scopes: ["user"] } }] })` with `currentDate` from `question_date`.
- **Same-model Hybrid-RAG arm (`--mode hybrid-rag`):** Indexes the exact same turns using BM25 + dense cosine RRF over the same embedding model and feeds top-K turns to the same reader model.
- **Provenance logging:** Every run logs installed `@future-agi/omega-memory` and `@future-agi/omega-core` versions, Node version, endpoint URLs, provider-returned `servedModels`, retries, `selectorFallbacks`, and per-question token/USD usage into `<out>.costs.jsonl`.
- **Resumable checkpoints:** Completed questions are appended atomically to `<out>` so interrupted runs resume automatically.
