#!/usr/bin/env node
/**
 * Omega Memory evaluation adapter (self-reported) for @future-agi/omega-memory + @future-agi/omega-core.
 *
 * Uses zero custom retrieval flags or benchmark-specific heuristics:
 *   - InMemoryMemoryStore({ embedder })
 *   - ingestMemoryConversation(...)
 *   - createOmega({ providers, memory: store, agents: [{ memory: { enabled: true, scopes: ["user"] } }] })
 *
 * Outputs canonical LongMemEval JSONL (`{"question_id", "hypothesis"}`) ready for:
 *   python3 src/evaluation/evaluate_qa.py gpt-4o <out.jsonl> data/longmemeval_s_cleaned.json
 */
import fs from "node:fs";
import path from "node:path";
import { InMemoryMemoryStore, ingestMemoryConversation } from "@future-agi/omega-memory";
import { createOmega, InMemoryTraceSink } from "@future-agi/omega-core";

function parseArgs(argv) {
  const out = {
    data: "../../data/longmemeval_s_cleaned.json",
    outFile: "./omega_longmemeval_preds.jsonl",
    model: process.env.OMEGA_MODEL || "gpt-4o-2024-08-06",
    embeddingModel: process.env.OMEGA_EMBEDDING_MODEL || "text-embedding-3-small",
    baseUrl: (process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, ""),
    embeddingBaseUrl: (process.env.OPENAI_EMBEDDING_BASE_URL || process.env.OPENAI_BASE_URL || "https://api.openai.com/v1").replace(/\/+$/, ""),
    concurrency: 8,
    limit: 0,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--data") out.data = argv[++i];
    else if (a === "--out") out.outFile = argv[++i];
    else if (a === "--model") out.model = argv[++i];
    else if (a === "--embedding-model") out.embeddingModel = argv[++i];
    else if (a === "--base-url") out.baseUrl = argv[++i].replace(/\/+$/, "");
    else if (a === "--embedding-base-url") out.embeddingBaseUrl = argv[++i].replace(/\/+$/, "");
    else if (a === "--concurrency") out.concurrency = Number(argv[++i]);
    else if (a === "--limit") out.limit = Number(argv[++i]);
  }
  return out;
}

// Parse LongMemEval timestamp "2023/05/20 (Sat) 02:21" -> ISO timestamp + YYYY-MM-DD day
function parseLmeDate(raw) {
  const m = String(raw || "").match(/(\d{4})\/(\d{2})\/(\d{2})(?:\s*\([^)]*\))?\s*(\d{2}):(\d{2})/);
  if (!m) return { iso: undefined, day: undefined };
  const [, y, mo, d, hh, mm] = m;
  return { iso: `${y}-${mo}-${d}T${hh}:${mm}:00.000Z`, day: `${y}-${mo}-${d}` };
}

function makeEmbedder(baseUrl, apiKey, embeddingModel) {
  const url = `${baseUrl}/embeddings`;
  return {
    id: embeddingModel,
    async embed(text) {
      const res = await this.embedMany([text]);
      return res[0].vector;
    },
    async embedMany(texts) {
      if (!texts || texts.length === 0) return [];
      const out = [];
      const BATCH = 128;
      for (let i = 0; i < texts.length; i += BATCH) {
        const chunk = texts.slice(i, i + BATCH).map((t) => (typeof t === "string" && t.trim() ? t.slice(0, 24000) : " "));
        const resp = await fetch(url, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${apiKey}`,
          },
          body: JSON.stringify({ model: embeddingModel, input: chunk }),
        });
        if (!resp.ok) {
          throw new Error(`Embeddings HTTP ${resp.status}: ${await resp.text()}`);
        }
        const json = await resp.json();
        const sorted = [...json.data].sort((a, b) => a.index - b.index);
        for (const item of sorted) {
          out.push({ vector: item.embedding, degraded: false });
        }
      }
      return out;
    },
  };
}

function makeOpenAICompatibleProvider(baseUrl, apiKey, model) {
  const url = `${baseUrl}/chat/completions`;
  return {
    id: "openai-compatible",
    requestModel: model,
    supports: ["text"],
    capabilities: {
      reasoningEffort: { value: "yes" },
    },
    async generate(request) {
      const messages = request.messages.map((m) => ({
        role: m.role === "developer" ? "system" : m.role,
        content:
          typeof m.content === "string"
            ? m.content
            : Array.isArray(m.content)
              ? m.content.map((p) => (typeof p === "string" ? p : p.text ?? "")).join("\n")
              : String(m.content ?? ""),
      }));
      const body = {
        model,
        messages,
        temperature: request.temperature ?? 0,
        max_tokens: request.maxOutputTokens ?? 2048,
        ...(request.reasoningEffort ? { reasoning: { effort: request.reasoningEffort } } : {}),
      };
      const resp = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify(body),
        signal: request.signal,
      });
      if (!resp.ok) {
        throw new Error(`Chat HTTP ${resp.status}: ${await resp.text()}`);
      }
      const data = await resp.json();
      const choice = data.choices?.[0];
      return {
        content: choice?.message?.content ?? "",
        finishReason: choice?.finish_reason === "length" ? "max_tokens" : "stop",
        usage: {
          inputTokens: data.usage?.prompt_tokens ?? 0,
          outputTokens: data.usage?.completion_tokens ?? 0,
          totalTokens: data.usage?.total_tokens ?? 0,
        },
      };
    },
  };
}

async function runQuestion(item, embedder, provider) {
  const qid = item.question_id;
  const store = new InMemoryMemoryStore({ embedder });

  const sessions = item.haystack_sessions || [];
  const sessionIds = item.haystack_session_ids || [];
  const dates = item.haystack_dates || [];

  for (let s = 0; s < sessions.length; s++) {
    const sess = sessions[s] || [];
    const sid = sessionIds[s] || `sess_${s}`;
    const { iso } = parseLmeDate(dates[s]);
    const turns = [];
    let tidx = 0;
    for (let t = 0; t < sess.length; t++) {
      const turn = sess[t];
      const text = String(turn?.content ?? "").trim();
      if (!text) continue;
      const role = turn.role === "assistant" ? "assistant" : "user";
      turns.push({
        turnIndex: tidx++,
        turnId: `${sid}_t${t}`,
        speaker: role,
        role,
        content: text,
        ...(iso ? { timestamp: iso } : {}),
      });
    }
    if (turns.length === 0) continue;
    await ingestMemoryConversation(
      {
        conversationId: `conv_${qid}_${s}`,
        sessionId: sid,
        binding: { scope: "user", ownerId: qid },
        participants: [
          { id: "user", name: "User" },
          { id: "assistant", name: "Assistant" },
        ],
        turns,
      },
      { store }
    );
  }

  const trace = new InMemoryTraceSink();
  const agent = {
    id: "omega-memory-agent",
    name: "Omega Memory Agent",
    model: provider.id,
    instructions:
      "You are a helpful assistant answering questions about past conversations with the user. " +
      "Answer concisely and accurately based on the recalled memories. " +
      "If the recalled memories do not contain the information needed to answer the question, state clearly that you do not have that information.",
    memory: { enabled: true, scopes: ["user"] },
  };
  const app = createOmega({
    providers: [provider],
    memory: store,
    trace,
    agents: [agent],
    defaultAgent: agent.id,
  });

  const { day: currentDate } = parseLmeDate(item.question_date);
  const runOut = await app.run(item.question, {
    userId: qid,
    sessionId: `eval_${qid}`,
    ...(currentDate ? { currentDate } : {}),
  });

  const hypothesis = (
    typeof runOut.content === "string"
      ? runOut.content
      : Array.isArray(runOut.content)
        ? runOut.content.map((p) => (typeof p === "string" ? p : p.text ?? "")).join("\n")
        : ""
  ).trim();

  return { question_id: qid, hypothesis };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const apiKey = process.env.OPENAI_API_KEY;
  const embApiKey = process.env.OPENAI_EMBEDDING_API_KEY || apiKey;
  if (!apiKey) {
    console.error("Error: OPENAI_API_KEY must be set.");
    process.exit(1);
  }

  let items = JSON.parse(fs.readFileSync(args.data, "utf8"));
  if (args.limit > 0) items = items.slice(0, args.limit);

  const done = new Map();
  fs.mkdirSync(path.dirname(path.resolve(args.outFile)), { recursive: true });
  if (fs.existsSync(args.outFile)) {
    for (const line of fs.readFileSync(args.outFile, "utf8").split("\n")) {
      if (!line.trim()) continue;
      try {
        const rec = JSON.parse(line);
        if (rec.question_id && rec.hypothesis) done.set(rec.question_id, rec);
      } catch {
        // ignore partial trailing line
      }
    }
  }
  const todo = items.filter((x) => !done.has(x.question_id));
  console.log(`[omega-memory] model=${args.model} emb=${args.embeddingModel} total=${items.length} cached=${done.size} todo=${todo.length}`);

  const embedder = makeEmbedder(args.embeddingBaseUrl, embApiKey, args.embeddingModel);
  const provider = makeOpenAICompatibleProvider(args.baseUrl, apiKey, args.model);

  let nextIdx = 0;
  let completed = 0;
  async function worker() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= todo.length) break;
      const item = todo[idx];
      let lastErr;
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const rec = await runQuestion(item, embedder, provider);
          fs.appendFileSync(args.outFile, JSON.stringify(rec) + "\n");
          done.set(rec.question_id, rec);
          completed++;
          if (completed % 10 === 0 || completed === todo.length) {
            console.log(`[omega-memory] ${done.size}/${items.length} done`);
          }
          lastErr = undefined;
          break;
        } catch (err) {
          lastErr = err;
          await new Promise((r) => setTimeout(r, 2000 * attempt));
        }
      }
      if (lastErr) throw lastErr;
    }
  }

  await Promise.all(Array.from({ length: Math.min(args.concurrency, Math.max(1, todo.length)) }, () => worker()));

  const ordered = items.map((x) => done.get(x.question_id)).filter(Boolean);
  fs.writeFileSync(args.outFile, ordered.map((r) => JSON.stringify(r)).join("\n") + "\n");
  console.log(`[omega-memory] Wrote ${ordered.length} predictions -> ${args.outFile}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
