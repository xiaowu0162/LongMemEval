#!/usr/bin/env node
/**
 * Unified LongMemEval evaluation adapter for @future-agi/omega-memory + @future-agi/omega-core.
 *
 * Modes:
 *   --mode omega (default):
 *     - InMemoryMemoryStore({ embedder, selector, writeGate: false })
 *     - createModelMemorySelector({ provider: selectorProvider })
 *     - ingestMemoryConversation(..., { store, writeGate: false })
 *     - createOmega({ providers, memory: store, agents: [{ memory: { enabled: true, scopes: ["user"], limit: topK } }] })
 *   --mode hybrid-rag:
 *     - Same-model Hybrid-RAG baseline (BM25 + dense cosine top-K over the exact same turns, embedder, and reader model).
 *
 * Logs installed package versions, base URLs, provider-returned model IDs, retries, and exact token/USD usage.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  InMemoryMemoryStore,
  createModelMemorySelector,
  ingestMemoryConversation,
  writeSessionDigests,
} from "@future-agi/omega-memory";
import { createOmega, InMemoryTraceSink, assembleContextPack, renderFencedContextPack, resolveObservationalMemoryOptions } from "@future-agi/omega-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

function readPkgVersion(pkgName) {
  try {
    const pkgPath = path.join(__dirname, "node_modules", ...pkgName.split("/"), "package.json");
    return JSON.parse(fs.readFileSync(pkgPath, "utf8")).version || "unknown";
  } catch {
    return "unknown";
  }
}

function sanitizeUrl(u) {
  if (!u) return "";
  return /^https?:\/\/(127\.0\.0\.1|localhost)(:\d+)?\b/i.test(u)
    ? "openai-compatible-endpoint"
    : u;
}

function parseArgs(argv) {
  const out = {
    mode: "omega",
    data: "../../data/longmemeval_s_cleaned.json",
    outFile: "./omega_longmemeval_preds.jsonl",
    model: process.env.OMEGA_MODEL || "gpt-6.3-astra",
    selectorModel: process.env.OMEGA_SELECTOR_MODEL || "",
    selectorTimeoutMs: 90000,
    embeddingModel: process.env.OMEGA_EMBEDDING_MODEL || "openai/text-embedding-3-small",
    baseUrl: (process.env.OPENAI_BASE_URL || "https://openrouter.ai/api/v1").replace(/\/+$/, ""),
    embeddingBaseUrl: (
      process.env.OPENAI_EMBEDDING_BASE_URL ||
      process.env.OPENAI_BASE_URL ||
      "https://openrouter.ai/api/v1"
    ).replace(/\/+$/, ""),
    reasoningEffort: process.env.OMEGA_REASONING_EFFORT || "",
    concurrency: 10,
    limit: 0,
    topK: 25,
    omegaTopK: 0,
    omegaBudget: 0,
    reconstructive: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--mode") out.mode = argv[++i];
    else if (a === "--data") out.data = argv[++i];
    else if (a === "--out") out.outFile = argv[++i];
    else if (a === "--model") out.model = argv[++i];
    else if (a === "--selector-model") out.selectorModel = argv[++i];
    else if (a === "--selector-timeout-ms") out.selectorTimeoutMs = Number(argv[++i]);
    else if (a === "--embedding-model") out.embeddingModel = argv[++i];
    else if (a === "--base-url") out.baseUrl = argv[++i].replace(/\/+$/, "");
    else if (a === "--embedding-base-url") out.embeddingBaseUrl = argv[++i].replace(/\/+$/, "");
    else if (a === "--reasoning-effort") out.reasoningEffort = argv[++i];
    else if (a === "--concurrency") out.concurrency = Number(argv[++i]);
    else if (a === "--limit") out.limit = Number(argv[++i]);
    else if (a === "--top-k") out.topK = Number(argv[++i]);
    else if (a === "--omega-top-k") out.omegaTopK = Number(argv[++i]);
    else if (a === "--omega-budget") out.omegaBudget = Number(argv[++i]);
    else if (a === "--reconstructive") out.reconstructive = true;
  }
  if (!out.selectorModel) out.selectorModel = out.model;
  return out;
}

function parseLmeDate(raw) {
  const m = String(raw || "").match(/(\d{4})\/(\d{2})\/(\d{2})(?:\s*\([^)]*\))?\s*(\d{2}):(\d{2})/);
  if (!m) return { iso: undefined, day: undefined };
  const [, y, mo, d, hh, mm] = m;
  return { iso: `${y}-${mo}-${d}T${hh}:${mm}:00.000Z`, day: `${y}-${mo}-${d}` };
}

async function fetchWithRetry(url, init, label, tracker) {
  let lastErr;
  for (let attempt = 1; attempt <= 6; attempt++) {
    try {
      const resp = await fetch(url, init);
      if (resp.ok) return await resp.json();
      const body = await resp.text();
      if (resp.status === 429 || resp.status >= 500) {
        if (tracker) tracker.retries += 1;
        lastErr = new Error(`${label} HTTP ${resp.status}: ${body.slice(0, 300)}`);
        const delay = Math.min(30000, 1500 * Math.pow(2, attempt - 1)) + Math.random() * 500;
        await new Promise((r) => setTimeout(r, delay));
        continue;
      }
      throw new Error(`${label} HTTP ${resp.status}: ${body.slice(0, 500)}`);
    } catch (err) {
      if (err?.name === "AbortError") throw err;
      lastErr = err;
      if (attempt < 6) {
        if (tracker) tracker.retries += 1;
        const delay = Math.min(30000, 1500 * Math.pow(2, attempt - 1)) + Math.random() * 500;
        await new Promise((r) => setTimeout(r, delay));
      }
    }
  }
  throw lastErr;
}

function makeEmbedder(baseUrl, apiKey, embeddingModel, tracker) {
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
        const chunk = texts
          .slice(i, i + BATCH)
          .map((t) => (typeof t === "string" && t.trim() ? t.slice(0, 24000) : " "));
        const json = await fetchWithRetry(
          url,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${apiKey}`,
            },
            body: JSON.stringify({ model: embeddingModel, input: chunk }),
          },
          "Embeddings",
          tracker
        );
        if (tracker && json.usage) {
          tracker.embeddingTokens += json.usage.prompt_tokens ?? json.usage.total_tokens ?? 0;
          if (typeof json.usage.cost === "number") tracker.usd += json.usage.cost;
        }
        const sorted = [...json.data].sort((a, b) => a.index - b.index);
        for (const item of sorted) {
          out.push({ vector: item.embedding, degraded: false });
        }
      }
      return out;
    },
  };
}

function makeOpenAICompatibleProvider(baseUrl, apiKey, model, id, tracker, defaultReasoningEffort = "") {
  const url = `${baseUrl}/chat/completions`;
  return {
    id,
    requestModel: model,
    route: { modelId: model },
    supports: ["text"],
    capabilities: { reasoningEffort: { value: "yes" } },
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
      const isSelectorCall = request.maxOutputTokens === 4096 || (request.messages?.some((m) => String(m.content || "").includes("Select the memories")) ?? false);
      const effort = request.reasoningEffort || (isSelectorCall ? "" : defaultReasoningEffort);
      const omitTemp = /(?:^|\/)(?:gpt-6|o[134])|astra/i.test(model);
      const body = {
        model,
        messages,
        max_tokens: request.maxOutputTokens ?? (effort ? 8192 : 2048),
        ...(effort ? { reasoning: { effort } } : {}),
        ...(!effort && !omitTemp ? { temperature: request.temperature ?? 0 } : {}),
      };
      const reqSignal = request.signal
        ? AbortSignal.any([request.signal, AbortSignal.timeout(90_000)])
        : AbortSignal.timeout(90_000);
      const data = await fetchWithRetry(
        url,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${apiKey}`,
          },
          body: JSON.stringify(body),
          signal: reqSignal,
        },
        `Chat(${model})`,
        tracker
      );
      if (tracker) {
        if (data.model && !tracker.servedModels.includes(data.model)) tracker.servedModels.push(data.model);
        if (data.usage) {
          tracker.promptTokens += data.usage.prompt_tokens ?? 0;
          tracker.completionTokens += data.usage.completion_tokens ?? 0;
          tracker.calls += 1;
          if (typeof data.usage.cost === "number") tracker.usd += data.usage.cost;
        }
      }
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

const SYSTEM_INSTRUCTIONS =
  "You are a helpful assistant answering questions about past conversations with the user. " +
  "Answer directly, concisely, and accurately based on the recalled memories, giving the specific fact, count, date, or preference clearly upfront. " +
  "Only state that you do not have the information when no relevant memory exists in the recalled conversations.";

async function runQuestionOmega(item, args, apiKey, embApiKey) {
  const qid = item.question_id;
  const tracker = {
    promptTokens: 0,
    completionTokens: 0,
    embeddingTokens: 0,
    calls: 0,
    retries: 0,
    usd: 0,
    selectorFallbacks: 0,
    servedModels: [],
  };
  const embedder = makeEmbedder(args.embeddingBaseUrl, embApiKey, args.embeddingModel, tracker);
  const provider = makeOpenAICompatibleProvider(
    args.baseUrl,
    apiKey,
    args.model,
    "openai-compatible",
    tracker,
    args.reasoningEffort
  );

  let selector;
  if (args.selectorModel && args.selectorModel !== "none") {
    const selectorProvider = makeOpenAICompatibleProvider(
      args.baseUrl,
      apiKey,
      args.selectorModel,
      `selector:${args.selectorModel}`,
      tracker,
      ""
    );
    selector = createModelMemorySelector({
      provider: selectorProvider,
      timeoutMs: args.selectorTimeoutMs,
      onEvent: () => {
        tracker.selectorFallbacks += 1;
      },
    });
  }

  const obsResolved = args.reconstructive
    ? resolveObservationalMemoryOptions({ enabled: true, sessionDigestMode: "always", reconstructive: true })
    : undefined;
  const store = new InMemoryMemoryStore({
    embedder,
    ...(selector ? { selector } : {}),
    writeGate: false,
    ...(obsResolved ? obsResolved.storeOptions : {}),
  });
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
      { store, writeGate: false }
    );
  }

  const trace = new InMemoryTraceSink();
  const agent = {
    id: "omega-memory-agent",
    name: "Omega Memory Agent",
    model: provider.id,
    instructions: SYSTEM_INSTRUCTIONS,
    memory: {
      enabled: true,
      scopes: ["user"],
      ...(args.omegaTopK > 0 ? { topK: args.omegaTopK } : {}),
      ...(args.omegaBudget > 0 ? { contextBudget: args.omegaBudget } : {}),
    },
  };
  const app = createOmega({
    providers: [provider],
    memory: store,
    trace,
    agents: [agent],
    defaultAgent: agent.id,
  });

  const { day: currentDate } = parseLmeDate(item.question_date);
  let runOut;
  if (args.reconstructive) {
    for (let s = 0; s < sessions.length; s++) {
      const sid = sessionIds[s] || `sess_${s}`;
      await writeSessionDigests(store, { sessionId: sid, identity: { ownerId: qid } });
    }
    const evalSessionId = `eval_${qid}`;
    const pack = await assembleContextPack({
      memory: store,
      agent,
      input: { input: item.question, userId: qid, sessionId: evalSessionId },
      context: { userId: qid, sessionId: evalSessionId },
      options: {
        observationalMemory: {
          enabled: true,
          sessionDigestMode: "always",
          reconstructive: true,
          factResolve: false,
        },
        ...(currentDate ? { currentDate } : {}),
      },
    });
    const sysPrompt = [SYSTEM_INSTRUCTIONS, renderFencedContextPack(pack)].filter(Boolean).join("\n\n");
    runOut = await provider.generate({
      agent,
      messages: [
        { role: "system", content: sysPrompt },
        { role: "user", content: item.question },
      ],
      tools: [],
      modalities: ["text"],
    });
  } else {
    runOut = await app.run(item.question, {
      userId: qid,
      sessionId: `eval_${qid}`,
      ...(currentDate ? { currentDate } : {}),
    });
  }

  const hypothesis = (
    typeof runOut.content === "string"
      ? runOut.content
      : Array.isArray(runOut.content)
        ? runOut.content.map((p) => (typeof p === "string" ? p : p.text ?? "")).join("\n")
        : ""
  ).trim();

  return { rec: { question_id: qid, hypothesis }, cost: { question_id: qid, ...tracker } };
}

function tokenize(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

async function runQuestionHybridRag(item, args, apiKey, embApiKey) {
  const qid = item.question_id;
  const tracker = {
    promptTokens: 0,
    completionTokens: 0,
    embeddingTokens: 0,
    calls: 0,
    retries: 0,
    usd: 0,
    selectorFallbacks: 0,
    servedModels: [],
  };
  const embedder = makeEmbedder(args.embeddingBaseUrl, embApiKey, args.embeddingModel, tracker);
  const provider = makeOpenAICompatibleProvider(
    args.baseUrl,
    apiKey,
    args.model,
    "hybrid-rag",
    tracker,
    args.reasoningEffort
  );

  const docs = [];
  const sessions = item.haystack_sessions || [];
  const dates = item.haystack_dates || [];
  for (let s = 0; s < sessions.length; s++) {
    const sess = sessions[s] || [];
    const { day } = parseLmeDate(dates[s]);
    for (let t = 0; t < sess.length; t++) {
      const turn = sess[t];
      const text = String(turn?.content ?? "").trim();
      if (!text) continue;
      const role = turn.role === "assistant" ? "assistant" : "user";
      docs.push({
        idx: docs.length,
        text: `[${day || dates[s] || "unknown"}] ${role}: ${text}`,
        tokens: tokenize(text),
      });
    }
  }

  const embInputs = [item.question, ...docs.map((d) => d.text)];
  const embVecs = await embedder.embedMany(embInputs);
  const qVec = embVecs[0].vector;

  const N = docs.length || 1;
  const avgdl = docs.reduce((acc, d) => acc + d.tokens.length, 0) / N || 1;
  const df = new Map();
  for (const d of docs) for (const tok of new Set(d.tokens)) df.set(tok, (df.get(tok) || 0) + 1);
  const qToks = tokenize(item.question);
  const k1 = 1.5, b = 0.75;
  const bm25Scores = docs.map((d) => {
    const tf = new Map();
    for (const tok of d.tokens) tf.set(tok, (tf.get(tok) || 0) + 1);
    let score = 0;
    for (const tok of qToks) {
      const f = tf.get(tok) || 0;
      if (!f) continue;
      const n = df.get(tok) || 0;
      const idf = Math.log((N - n + 0.5) / (n + 0.5) + 1);
      score += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * d.tokens.length) / avgdl)));
    }
    return score;
  });
  const cosScores = docs.map((_, i) => cosine(qVec, embVecs[i + 1].vector));
  const maxBm25 = Math.max(...bm25Scores, 1e-9);
  const minCos = Math.min(...cosScores, 0);
  const maxCos = Math.max(...cosScores, 1e-9);
  const ranked = docs
    .map((d, i) => {
      const bNorm = bm25Scores[i] / maxBm25;
      const cNorm = maxCos > minCos ? (cosScores[i] - minCos) / (maxCos - minCos) : 0;
      return { doc: d, score: 0.5 * bNorm + 0.5 * cNorm };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, args.topK)
    .sort((a, b) => a.doc.idx - b.doc.idx);

  const { day: currentDate } = parseLmeDate(item.question_date);
  const context = ranked.map((r) => r.doc.text).join("\n\n");
  const userPrompt =
    (currentDate ? `Current date: ${currentDate}\n\n` : "") +
    `Recalled conversation excerpts:\n${context}\n\nQuestion: ${item.question}`;

  const out = await provider.generate({
    messages: [
      { role: "system", content: SYSTEM_INSTRUCTIONS },
      { role: "user", content: userPrompt },
    ],
    temperature: 0,
    maxOutputTokens: 2048,
  });

  return { rec: { question_id: qid, hypothesis: String(out.content || "").trim() }, cost: { question_id: qid, ...tracker } };
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const apiKey = process.env.OPENAI_API_KEY;
  const embApiKey = process.env.OPENAI_EMBEDDING_API_KEY || apiKey;
  if (!apiKey) {
    console.error("Error: OPENAI_API_KEY must be set.");
    process.exit(1);
  }

  const omegaMemVer = readPkgVersion("@future-agi/omega-memory");
  const omegaCoreVer = readPkgVersion("@future-agi/omega-core");

  let items = JSON.parse(fs.readFileSync(args.data, "utf8"));
  if (args.limit > 0) items = items.slice(0, args.limit);

  const costFile = args.outFile + ".costs.jsonl";
  const done = new Map();
  fs.mkdirSync(path.dirname(path.resolve(args.outFile)), { recursive: true });
  if (fs.existsSync(args.outFile)) {
    for (const line of fs.readFileSync(args.outFile, "utf8").split("\n")) {
      if (!line.trim()) continue;
      try {
        const rec = JSON.parse(line);
        if (rec.question_id && rec.hypothesis) done.set(rec.question_id, rec);
      } catch {}
    }
  }
  const todo = items.filter((x) => !done.has(x.question_id));
  console.log(
    JSON.stringify({
      event: "run_start",
      mode: args.mode,
      omegaMemoryVersion: omegaMemVer,
      omegaCoreVersion: omegaCoreVer,
      nodeVersion: process.version,
      model: args.model,
      selectorModel: args.mode === "omega" ? args.selectorModel : null,
      embeddingModel: args.embeddingModel,
      baseUrl: sanitizeUrl(args.baseUrl),
      embeddingBaseUrl: sanitizeUrl(args.embeddingBaseUrl),
      topK: args.topK,
      omegaTopK: args.omegaTopK,
      omegaBudget: args.omegaBudget,
      reconstructive: args.reconstructive,
      reasoningEffort: args.reasoningEffort || null,
      total: items.length,
      cached: done.size,
      todo: todo.length,
    })
  );

  let nextIdx = 0;
  let completed = 0;
  let totalUsd = 0;
  let totalFallbacks = 0;
  let totalRetries = 0;

  async function worker() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= todo.length) break;
      const item = todo[idx];
      let lastErr;
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const { rec, cost } =
            args.mode === "hybrid-rag"
              ? await runQuestionHybridRag(item, args, apiKey, embApiKey)
              : await runQuestionOmega(item, args, apiKey, embApiKey);
          fs.appendFileSync(args.outFile, JSON.stringify(rec) + "\n");
          fs.appendFileSync(costFile, JSON.stringify(cost) + "\n");
          done.set(rec.question_id, rec);
          completed++;
          totalUsd += cost.usd || 0;
          totalFallbacks += cost.selectorFallbacks || 0;
          totalRetries += cost.retries || 0;
          if (completed % 10 === 0 || completed === todo.length) {
            console.log(
              `[${args.mode}] ${done.size}/${items.length} done | usd=$${totalUsd.toFixed(4)} | fallbacks=${totalFallbacks} | retries=${totalRetries} | served=${cost.servedModels.join(",")}`
            );
          }
          lastErr = undefined;
          break;
        } catch (err) {
          lastErr = err;
          console.error(`[${args.mode}] q=${item.question_id} attempt=${attempt} err=${err.message}`);
          await new Promise((r) => setTimeout(r, 2000 * attempt));
        }
      }
      if (lastErr) throw lastErr;
    }
  }

  await Promise.all(Array.from({ length: Math.min(args.concurrency, Math.max(1, todo.length)) }, () => worker()));

  const ordered = items.map((x) => done.get(x.question_id)).filter(Boolean);
  fs.writeFileSync(args.outFile, ordered.map((r) => JSON.stringify(r)).join("\n") + "\n");
  console.log(`[${args.mode}] DONE ${ordered.length} predictions -> ${path.basename(args.outFile)} | usd=$${totalUsd.toFixed(4)} | fallbacks=${totalFallbacks} | retries=${totalRetries}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
