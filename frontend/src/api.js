const BASE = "/api";

class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

// Header names for a visitor's own provider keys. The gateway forwards them
// with that request only.
const PROVIDER_KEY_HEADERS = {
  anthropic: "X-Anthropic-Api-Key",
  openai: "X-OpenAI-Api-Key",
};

async function request(path, { apiKey, providerKeys = {}, ...options } = {}) {
  const headers = { ...(options.headers || {}) };
  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }
  for (const [provider, header] of Object.entries(PROVIDER_KEY_HEADERS)) {
    const key = providerKeys[provider]?.trim();
    if (key) headers[header] = key;
  }

  const response = await fetch(`${BASE}${path}`, { ...options, headers });

  let body = null;
  try {
    body = await response.json();
  } catch {
    // non-JSON error body
  }

  if (!response.ok) {
    const detail =
      (body && body.detail) || `Request failed with status ${response.status}`;
    throw new ApiError(response.status, detail);
  }

  return body;
}

export function getHealth() {
  return request("/health");
}

export function listModels({ apiKey, providerKeys }) {
  return request("/v1/models", { apiKey, providerKeys });
}

export function chatCompletion({ apiKey, providerKeys, content, model = "auto" }) {
  return request("/v1/chat/completions", {
    apiKey,
    providerKeys,
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content }],
      max_tokens: 256,
      // Low but non-zero: steadier facts from small models, still not cached.
      temperature: 0.2,
    }),
  });
}

export function ragQuery({ apiKey, providerKeys, query, model = "auto", topK = 3 }) {
  return request("/v1/rag/query", {
    apiKey,
    providerKeys,
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      top_k: topK,
      model: model === "auto" ? null : model,
    }),
  });
}

export function uploadDocument({ apiKey, file }) {
  const form = new FormData();
  form.append("file", file);
  return request("/v1/documents/upload", {
    apiKey,
    method: "POST",
    body: form,
  });
}
