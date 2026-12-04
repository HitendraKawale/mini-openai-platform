import { useEffect, useRef, useState } from "react";
import { chatCompletion, getHealth, listModels, ragQuery, uploadDocument } from "./api.js";

const KEY_STORAGE = "mini-openai-api-key";
// Visitors' own Anthropic/OpenAI keys live in sessionStorage: they survive a
// reload but are gone when the tab closes.
const PROVIDER_KEYS_STORAGE = "mini-openai-provider-keys";

function readProviderKeys() {
  try {
    return JSON.parse(sessionStorage.getItem(PROVIDER_KEYS_STORAGE)) || {};
  } catch {
    return {};
  }
}

// One click per demo beat. RAG examples assume evals/corpus/*.txt is uploaded.
const EXAMPLES = {
  chat: [
    "What is the capital of France?",
    "Explain why the sky is blue and compare it with why sunsets look red, in two sentences.",
  ],
  rag: [
    "What does HNSW stand for?",
    "what does HNSW stand for",
    "What goes wrong when chunks are too large?",
    "What goes wrong when chunks are too small?",
  ],
};

function Badge({ tone = "gray", children }) {
  return <span className={`badge badge-${tone}`}>{children}</span>;
}

function RoutingBadges({ routing, model }) {
  if (!routing) {
    return model ? <Badge tone="blue">{model}</Badge> : null;
  }

  const tone =
    routing.decision === "routed_small"
      ? "green"
      : routing.decision === "routed_large"
        ? "amber"
        : "blue";

  return (
    <>
      <Badge tone="blue">{model}</Badge>
      <Badge tone={tone}>
        {routing.decision.replace("_", " ")}
        {routing.difficulty != null && ` · difficulty ${routing.difficulty}`}
      </Badge>
      {routing.fallback_used && <Badge tone="red">fallback</Badge>}
    </>
  );
}

function Sources({ sources }) {
  if (!sources || sources.length === 0) return null;

  return (
    <details className="sources">
      <summary>
        {sources.length} source{sources.length > 1 ? "s" : ""}
      </summary>
      {sources.map((source) => (
        <div className="source" key={source.chunk_id}>
          <div className="source-head">
            <span>{source.chunk_id}</span>
            <span>score {source.score.toFixed(3)}</span>
          </div>
          <p>{source.text}</p>
        </div>
      ))}
    </details>
  );
}

function CacheBadge({ meta }) {
  if (meta.cached !== true) {
    return meta.cached === false ? <Badge tone="gray">generated</Badge> : null;
  }
  const match = meta.cacheMatch;
  return (
    <Badge tone="green">
      ⚡ semantic cache
      {match && ` · ${match.similarity.toFixed(3)} match of “${match.query}”`}
    </Badge>
  );
}

function CostBadges({ meta }) {
  return (
    <>
      {meta.costUsd > 0 && <Badge tone="gray">${meta.costUsd.toFixed(6)}</Badge>}
      {meta.keySource === "user" && <Badge tone="blue">your key</Badge>}
      {meta.keySource === "server" && <Badge tone="gray">server key</Badge>}
    </>
  );
}

function ProviderKeys({ keys, onChange }) {
  const field = (provider, label) => (
    <label>
      <span>{label}</span>
      <input
        className="key"
        type="password"
        autoComplete="off"
        placeholder="paste key"
        value={keys[provider] || ""}
        onChange={(e) => onChange({ ...keys, [provider]: e.target.value })}
      />
    </label>
  );
  return (
    <div className="provider-keys">
      {field("anthropic", "Anthropic")}
      {field("openai", "OpenAI")}
      <p>
        Kept in this tab until you close it. The server passes it to Anthropic or OpenAI with
        your requests and never stores it.
      </p>
    </div>
  );
}

function Message({ message }) {
  if (message.role === "user") {
    return <div className="msg msg-user">{message.text}</div>;
  }

  if (message.role === "error") {
    return <div className="msg msg-error">{message.text}</div>;
  }

  if (message.role === "info") {
    return <div className="msg msg-info">{message.text}</div>;
  }

  const meta = message.meta || {};
  return (
    <div className="msg msg-assistant">
      <p className="answer">{message.text}</p>
      <div className="meta">
        <CacheBadge meta={meta} />
        <RoutingBadges routing={meta.routing} model={meta.model} />
        <CostBadges meta={meta} />
        {meta.latencyMs != null && (
          <Badge tone="gray">{(meta.latencyMs / 1000).toFixed(2)}s</Badge>
        )}
      </div>
      <Sources sources={meta.sources} />
    </div>
  );
}

export default function App() {
  const [apiKey, setApiKey] = useState(
    () => localStorage.getItem(KEY_STORAGE) || "dev-secret-key"
  );
  const [mode, setMode] = useState("rag");
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [healthy, setHealthy] = useState(null);
  const [providerKeys, setProviderKeys] = useState(readProviderKeys);
  const [showKeys, setShowKeys] = useState(false);
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("auto");
  const fileRef = useRef(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    localStorage.setItem(KEY_STORAGE, apiKey);
  }, [apiKey]);

  useEffect(() => {
    try {
      sessionStorage.setItem(PROVIDER_KEYS_STORAGE, JSON.stringify(providerKeys));
    } catch {
      // storage blocked: keys stay in memory for this page
    }
  }, [providerKeys]);

  // Which models can serve depends on the keys the visitor has given.
  useEffect(() => {
    let cancelled = false;
    listModels({ apiKey, providerKeys })
      .then((list) => !cancelled && setModels(list.data))
      .catch(() => !cancelled && setModels([]));
    return () => {
      cancelled = true;
    };
  }, [apiKey, providerKeys]);

  useEffect(() => {
    let cancelled = false;
    const check = () =>
      getHealth()
        .then((h) => !cancelled && setHealthy(h.status === "ok"))
        .catch(() => !cancelled && setHealthy(false));
    check();
    const interval = setInterval(check, 15000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const append = (message) => setMessages((prev) => [...prev, message]);
  const tierName = (tier) =>
    models.find((m) => m.tier === tier)?.id ?? `the ${tier} model`;

  async function send(text = input.trim()) {
    if (!text || busy) return;

    setInput("");
    append({ role: "user", text });
    setBusy(true);

    const started = performance.now();
    try {
      if (mode === "rag") {
        const result = await ragQuery({ apiKey, providerKeys, model, query: text });
        append({
          role: "assistant",
          text: result.answer,
          meta: {
            cached: result.cached,
            cacheMatch: result.cache_match,
            model: result.model,
            routing: result.routing,
            costUsd: result.cost_usd,
            keySource: result.key_source,
            sources: result.sources,
            latencyMs: performance.now() - started,
          },
        });
      } else {
        const result = await chatCompletion({ apiKey, providerKeys, model, content: text });
        append({
          role: "assistant",
          text: result.choices[0].message.content,
          meta: {
            model: result.model,
            routing: result.routing,
            costUsd: result.cost_usd,
            keySource: result.key_source,
            latencyMs: performance.now() - started,
          },
        });
      }
    } catch (err) {
      const hint = err.status === 401 ? " — check the API key in the top bar" : "";
      append({ role: "error", text: `${err.message}${hint}` });
    } finally {
      setBusy(false);
    }
  }

  async function onUpload(event) {
    const files = [...(event.target.files || [])];
    event.target.value = "";
    if (files.length === 0) return;

    setBusy(true);
    for (const file of files) {
      try {
        const result = await uploadDocument({ apiKey, file });
        append({
          role: "info",
          text: `Indexed ${result.filename} (${result.chunk_count} chunk${result.chunk_count === 1 ? "" : "s"}). Semantic cache cleared.`,
        });
      } catch (err) {
        append({ role: "error", text: `${file.name}: ${err.message}` });
      }
    }
    setBusy(false);
  }

  return (
    <div className="app">
      <header>
        <div className="brand">
          <span
            className={`dot ${healthy == null ? "dot-unknown" : healthy ? "dot-ok" : "dot-bad"}`}
            title={healthy ? "gateway healthy" : "gateway unreachable"}
          />
          <h1>Mini OpenAI Platform</h1>
        </div>
        <div className="controls">
          <div className="mode">
            <button
              className={mode === "rag" ? "active" : ""}
              onClick={() => setMode("rag")}
            >
              RAG
            </button>
            <button
              className={mode === "chat" ? "active" : ""}
              onClick={() => setMode("chat")}
            >
              Chat
            </button>
          </div>
          <select
            className="model"
            aria-label="Model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            <option value="auto">Auto</option>
            {models.map((m) => (
              <option key={m.id} value={m.id} disabled={!m.usable}>
                {m.usable ? m.id : `${m.id} (needs a key)`}
              </option>
            ))}
          </select>
          <button
            className={`keys-toggle ${showKeys ? "active" : ""}`}
            onClick={() => setShowKeys((open) => !open)}
            aria-expanded={showKeys}
          >
            API keys
          </button>
          <input
            className="key"
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder="API key"
            title="API key (stored in this browser only)"
          />
        </div>
      </header>
      {showKeys && <ProviderKeys keys={providerKeys} onChange={setProviderKeys} />}

      <main>
        {messages.length === 0 && (
          <div className="empty">
            <p>
              {mode === "rag"
                ? "Upload .txt or .md files with + docs, then ask about them. Answers cite the chunks they used. Asking the same question again, even reworded slightly, is answered from the semantic cache."
                : `Easy prompts go to ${tierName("small")} and harder ones to ${tierName("large")}. Each answer shows which model served it and the difficulty score behind that choice.`}
            </p>
          </div>
        )}
        {messages.length === 0 && (
          <div className="examples">
            {EXAMPLES[mode].map((example) => (
              <button key={example} onClick={() => send(example)} disabled={busy}>
                {example}
              </button>
            ))}
          </div>
        )}
        {messages.map((message, i) => (
          <Message key={i} message={message} />
        ))}
        {busy && <div className="msg msg-info pulse">thinking…</div>}
        <div ref={bottomRef} />
      </main>

      <footer>
        <button
          className="upload"
          onClick={() => fileRef.current?.click()}
          disabled={busy}
          title="Upload .txt or .md documents for RAG"
        >
          + docs
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".txt,.md"
          multiple
          hidden
          onChange={onUpload}
        />
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder={mode === "rag" ? "Ask about your documents…" : "Ask anything…"}
          disabled={busy}
        />
        <button className="send" onClick={() => send()} disabled={busy || !input.trim()}>
          Send
        </button>
      </footer>
    </div>
  );
}
