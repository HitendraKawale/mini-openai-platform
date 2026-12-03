# Mini OpenAI Platform

[![CI](https://github.com/HitendraKawale/mini-openai-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/HitendraKawale/mini-openai-platform/actions/workflows/ci.yml)

A self-hosted, OpenAI-compatible API for chat, embeddings and RAG. It runs on
a laptop with local models (Ollama, MiniLM, Qdrant) as five FastAPI services
behind one gateway, and the official `openai` Python SDK works against it
unchanged.

What it adds on top of a basic RAG stack:

- **Model routing.** A transparent heuristic sends easy prompts to `llama3.2:3b` and
  harder ones to `phi3`, and every response shows the decision and its score.
- **Semantic cache.** A repeated or lightly reworded question is answered
  from cache in about 50 ms instead of about 2.6 s. A lexical guard stops
  the cache from answering a *different* question that happens to embed
  nearby (see [why that matters](#semantic-cache)).
- **Retrieval quality gate.** CI starts the retrieval stack, runs a golden
  question set and fails the build if retrieval regresses.

![Semantic cache: a reworded question hits, a different question does not](docs/images/frontend-cache-guard.png)

*"too small" scores 0.974 against the cached "too large" question but is
answered fresh. The lowercase rewording is served from cache in 0.05 s and
shows which question it matched.*

## Quickstart

Requires Docker Desktop, Python 3.11 and [Ollama](https://ollama.com) running on the host.

```bash
ollama pull llama3.2:3b && ollama pull phi3:latest
make setup   # .venv with test dependencies
make up      # read-only preflight, then build and start; waits until healthy
```

Open **http://localhost:8080** (API key `dev-secret-key`).

- **Chat:** click the two example prompts. The first goes to `llama3.2:3b`,
  the second to `phi3`.
- **RAG:** use **+ docs** to upload `evals/corpus/*.txt`, click
  *What does HNSW stand for?*, open the sources, then click the lowercase
  repeat to get a cache hit. Then try *too large* followed by *too small*.

`make down` stops everything and keeps your indexed documents.
`make help` lists the other targets.

## Architecture

```
  browser ──► frontend :8080 (React, nginx proxies /api)     openai SDK / curl
                        │                                          │
                        └──────────────►  api-gateway :8000  ◄─────┘
                                     auth · rate limit · response cache
                                       │                   │
                                       ▼                   ▼
                          rag-service :8003  ──prompt──►  llm-service :8001
                          chunk · retrieve                difficulty router
                          semantic cache                  small ⇄ large tier
                            │          │                         │
                            ▼          ▼                         ▼
               embedding-service   Qdrant :6333            Ollama :11434
               :8002 MiniLM-L6     chunks + cache          (host, or in-stack
                                                            with the prod overlay)
```

| Service | Responsibility |
|---|---|
| **api-gateway** | OpenAI-shaped `/v1/chat/completions`, `/v1/embeddings`, plus `/v1/rag/query` and `/v1/documents/upload`. Bearer keys (constant-time compare), per-key sliding-window rate limit with `Retry-After`, a size-bounded cache for deterministic requests, and one place that turns downstream failures into safe 4xx/5xx messages. |
| **llm-service** | Ollama client with a fixed 4,096-token context. Chooses the tier and falls back to the other on a fast failure such as a missing model, but never on a timeout. |
| **embedding-service** | `all-MiniLM-L6-v2` (384-dim) on CPU; inference runs off the event loop. |
| **rag-service** | `.txt`/`.md` upload, 120-word chunks with 20-word overlap, top-k retrieval, grounded prompt, semantic cache. `/retrieve` returns retrieval only, with no LLM, for CI. |
| **frontend** | Shows the internals: serving model, routing score, cache match and similarity, sources with scores. |

Every service has `/health` (process is up; no dependency calls) and the
LLM and RAG services have `/ready` (dependencies reachable, probes bounded
to 2 s). All ports bind to `127.0.0.1`.

## Semantic cache

Answered RAG queries are stored in a second Qdrant collection keyed by
their embedding. A new query (same `top_k`) is served from cache when:

1. its cosine similarity to a cached query is **≥ 0.95**, and
2. a lexical check passes: a rewording may add or drop words, but may not
   swap a content word or add or remove a negation.

The second check exists because embedding similarity does not tell apart
questions with opposite meanings. With this model:

| Pair | Cosine | Similarity alone | With guard |
|---|---|---|---|
| chunks too **large** / too **small** | 0.974 | wrong answer served | miss ✅ |
| why do chunks overlap / why do chunks **not** overlap | 0.990 | wrong answer served | miss ✅ |
| When is the cache invalidated / When does the cache get invalidated | 0.989 | hit | hit ✅ |
| What does HNSW stand for? / What is HNSW short for? | 0.951 | hit | miss (trade-off) |

Entries expire after 10 minutes, and any document upload clears the cache.
The full measurements and reasoning are in
[docs/engineering-notes.md](docs/engineering-notes.md#2-semantic-cache-high-similarity--same-question).

## Model routing

`score_difficulty()` produces a score in `[0, 1]` from prompt length,
reasoning keywords (*explain, compare, why, step by step…*), number of
questions and code markers. Below `ROUTING_THRESHOLD` (0.3) the prompt goes
to the small tier. `"model": "auto"` enables routing, and a model name pins
it. The heuristic was chosen over a trained classifier because it adds no
latency, needs no labelled data and every decision can be explained.

![Routing badges in chat mode](docs/images/frontend-routing.png)

Limits worth knowing: it is a heuristic, so a short but hard question
can go to the small model. On a 16 GB Mac, Ollama keeps one model resident,
so switching tiers adds a model reload of roughly one to two seconds.
Set `ROUTING_ENABLED=false make up` to serve everything from `phi3`.

## Measured results

Apple M1, 16 GB RAM. Docker Desktop with 8 GB and 8 CPUs, Ollama 0.40 on
the host, monitoring off. Default settings: `top_k=3`, `num_ctx=4096`,
cache threshold 0.95. These are single runs on one machine, so treat them
as indicative rather than benchmarks.

| What | Result | How |
|---|---|---|
| End-to-end smoke test | 7/7 checks pass | `make verify-up && make verify` |
| RAG answer, generated (10 golden questions) | median 2.6 s, range 0.9–5.1 s | `evals/run_eval.py` |
| Same 10 questions repeated | 10/10 cache hits, median 0.05 s | `run_eval.py --skip-upload` |
| Retrieval hit rate @1 / MRR | 1.0 / 1.0 | `make eval` (the CI gate) |
| LLM-judge agreement with reference answers | 4.2 / 5 (noisy, see below) | `run_eval.py` without `--retrieval-only` |
| Embedding image | 1.55 GB (was 9.9 GB) | CPU-only PyTorch |
| Ollama memory for phi3 | ~3.8 GB (was ~55.7 GB) | explicit `num_ctx` |
| Unit tests | 89, under 3 s, no models or network | `make test` |

How to read these numbers honestly:

- The eval corpus is three short documents, one chunk each. At `top_k=3`
  every chunk is always returned, so the CI gate runs at `top_k=1`. Even
  so, the gate catches broken chunking or embeddings ([PR #4](https://github.com/HitendraKawale/mini-openai-platform/pull/4)
  shows it failing), not subtle ranking drift. A larger corpus would be needed
  for that.
- The judge is the same local models grading their own answers. Reading
  the 10 answers by hand, it scored a correct but incomplete answer 2/5
  and a partly wrong one 4/5. It is reported, not gated.

## Using the API

The official SDK works against it (tested with `openai` 3.63):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dev-secret-key")
reply = client.chat.completions.create(
    model="auto", messages=[{"role": "user", "content": "Capital of Japan?"}]
)
print(reply.model, reply.choices[0].message.content)   # llama3.2:3b Tokyo.
```

Full example: [examples/openai_sdk.py](examples/openai_sdk.py). Streaming,
tool calls and the other OpenAI endpoints are not implemented.

<details>
<summary>curl</summary>

```bash
KEY="Authorization: Bearer dev-secret-key"

curl localhost:8000/v1/chat/completions -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Briefly explain vector databases."}]}'

curl localhost:8000/v1/embeddings -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"input": ["Embeddings power semantic search."]}'

curl localhost:8000/v1/documents/upload -H "$KEY" -F "file=@evals/corpus/vector_databases.txt"

curl localhost:8000/v1/rag/query -H "$KEY" -H 'Content-Type: application/json' \
  -d '{"query": "What does HNSW stand for?", "top_k": 3}'
```
</details>

Errors are short and safe to show users, for example
`504 Generation timed out after 120s…`, `503 Vector store (Qdrant) is unavailable.`,
`429 Rate limit exceeded. Retry in 42 seconds.` Upstream stack traces never
reach the client.

## RAG sources

![RAG answer with sources, then a cache hit](docs/images/frontend-rag-cache.png)

## Testing

```bash
make test                     # 89 unit tests, one process per service
make verify-up && make verify # 7 end-to-end checks through the gateway
make eval                     # retrieval gate against the running rag-service
```

`make verify` uploads a synthetic document, so it refuses to run unless
`rag-service` is on the throwaway `portfolio_verify_chunks` collection that
`make verify-up` selects. Your own documents are never touched.

CI runs the unit tests, builds every image (including the frontend),
validates both Compose files and runs the retrieval gate, keeping
service logs when it fails.

![CI failing on a retrieval regression](docs/images/ci-quality-gate.png)

## Observability (optional)

```bash
COMPOSE_PROFILES=monitoring make up    # Prometheus :9090, Grafana :3000 (admin/admin)
```

The provisioned dashboard covers gateway traffic, token usage per model,
cache hit rate and LLM seconds saved, best-chunk similarity per query,
"insufficient context" answers, and routing decisions and fallbacks.

![Cache and retrieval panels](docs/images/grafana-cache-quality.png)

## Deploying to a VPS

The production overlay runs Ollama inside the stack and pulls both models
into a volume on first boot. Ports stay on loopback, so exposing the
service is a deliberate step:

```bash
# infrastructure/compose/.env
API_GATEWAY_API_KEYS=key-for-frontend,key-for-cli
GRAFANA_ADMIN_PASSWORD=<strong password>
CORS_ALLOWED_ORIGINS=https://demo.example.com

docker compose -f infrastructure/compose/docker-compose.yml \
               -f infrastructure/compose/docker-compose.prod.yml up -d --build
```

Then terminate TLS on the host, for example with Caddy:
`demo.example.com { reverse_proxy 127.0.0.1:8080 }`. The frontend proxies `/api`
to the gateway, so one hostname serves both. About 8 GB RAM runs both
tiers on CPU.

## Limitations

- Not production-hardened: single process per service, in-memory rate
  limits and gateway cache (lost on restart, not shared across replicas),
  API keys in environment variables.
- No streaming, no PDF ingestion, no per-user document isolation.
- The difficulty router and cache guard are heuristics, with their failure
  modes documented above.

## Layout

```
services/<name>/app     FastAPI service          services/<name>/tests  its unit tests
frontend/               React + nginx            evals/                 golden set, corpus, runner
infrastructure/         compose (base + prod)    scripts/               preflight, smoke test
monitoring/             Grafana dashboard        docs/                  engineering notes, demo guide
```
