# Engineering notes

Problems found while making the platform reliable on a 16 GB MacBook, what
was measured, and what changed. Each note links to the code that carries
the fix.

## 1. A 4 GB model asked for 55 GB of memory

**Symptom.** The first RAG answer after startup stalled, then the machine
began swapping.

**Cause.** Ollama sizes the KV cache for the model's full context window
unless the request says otherwise. Phi-3's window is 131,072 tokens. Ollama
reported a 48 GiB KV cache and about 55.7 GB total allocation for a model
whose weights are about 2.2 GB.

**Fix.** Every generation request sets `options.num_ctx` (default 4096,
`OLLAMA_NUM_CTX`). Total allocation dropped to about 3.8 GB. RAG prompts are
top-3 chunks of at most 120 words each, so 4,096 tokens is ample.
A regression test asserts the cap on every request:
[`test_every_request_caps_the_context_window`](../services/llm-service/tests/test_generate.py).

**Lesson.** The cost of serving a model depends on its runtime config as well
as its weights.

## 2. Semantic cache: high similarity ≠ same question

The cache serves a stored answer when a new query's embedding is close
enough (cosine ≥ 0.95) to an already answered one. These pairs were measured
with the service's own model, `all-MiniLM-L6-v2`:

| Query A | Query B | Cosine | Same question? |
|---|---|---|---|
| Why do consecutive chunks overlap? | Why do consecutive chunks **not** overlap? | **0.990** | No |
| When is the semantic cache invalidated? | When does the semantic cache get invalidated? | 0.989 | Yes |
| Why do consecutive chunks overlap? | Why **don't** consecutive chunks overlap? | **0.980** | No |
| Which metrics are used to evaluate retrieval quality? | What metrics evaluate retrieval quality? | 0.975 | Yes |
| What goes wrong when chunks are too **large**? | …too **small**? | **0.974** | No |
| What does HNSW stand for? | what does HNSW stand for | 0.955 | Yes |
| What does HNSW stand for? | What is HNSW short for? | 0.951 | Yes |
| How do you measure similarity between embeddings? | How is similarity between two embeddings measured? | 0.934 | Yes |
| How can a single request be traced across all the services? | How do I trace one request across services? | 0.875 | Yes |
| how does RAG work? | explain retrieval augmented generation | 0.100 | Yes |

No threshold separates these. Negations and antonym swaps score *higher*
than many genuine rewordings. With the threshold alone, asking "too small"
after "too large" returned the cached answer about large chunks.

**Fix.** A cheap lexical check runs after the similarity check:
[`same_question()`](../services/rag-service/app/services/semantic_cache.py).
A rewording may add or drop words, but it may not swap one content word for
another or add or remove a negation. This blocks every wrong hit above and
keeps case, punctuation and filler-word changes. Cost: some true
paraphrases now miss ("stand for" → "short for"). A miss costs one LLM call
(a few seconds). A wrong hit returns a confident wrong answer, so the check
errs toward misses.

**What it does not fix.** A query that *adds* a qualifier ("…in Qdrant?")
passes the check and relies on the threshold. Measured at 0.825, it is safely
below. The robust fix is a cross-encoder reranker on cache candidates. It
was left out to avoid a second model on a 16 GB laptop.

## 3. A 9.9 GB embedding image for a CPU-only service

`sentence-transformers` pulls `torch`, and the default PyPI index ships CUDA
builds: about 600 MB cuDNN and 480 MB cuBLAS wheels, among others. The image
reached 9.9 GB to run a 90 MB model on CPU. The Dockerfile now installs
`torch` from PyTorch's CPU index and pins `transformers`, which also keeps
builds reproducible.

## 4. Health checks that lied, and ones that hurt

- **Liveness vs readiness.** `/health` used to call Ollama and scan every
  document in Qdrant. A slow dependency made the *process* look dead, and
  each probe got more expensive as the corpus grew. Now `/health` is
  process-only, and `/ready` probes dependencies in parallel, each bounded
  to 2 s, with no corpus scan.
- **Blocking the event loop.** Embedding inference and every Qdrant call
  were synchronous calls inside `async` handlers. One long `encode()`
  stalled every other request on that worker, health checks included. They
  now run in Starlette's threadpool. A test holds `encode()` open and
  asserts `/health` still answers:
  [`test_health_answers_while_inference_is_running`](../services/embedding-service/tests/test_embed.py).
  The test fails if the threadpool change is reverted.

## 5. Errors that say what happened

Previously, a generation timeout reached the browser as
`500 Generation failed: ` followed by a raw exception string, sometimes with
an upstream HTML error page. Now:

| Situation | Status | Message |
|---|---|---|
| Ollama too slow | 504 | Generation timed out after 120s. Retry with a shorter prompt or fewer max tokens. |
| Ollama down / model missing | 502 | Ollama is unavailable or failed to generate… |
| Qdrant down | 503 | Vector store (Qdrant) is unavailable. |
| Unsupported upload | 400 | Only .txt and .md files are supported. |
| Rate limited | 429 + `Retry-After` | Rate limit exceeded. Retry in N seconds. |
| Anything unexpected downstream | 502 | `<service>` returned HTTP `<code>`. (no upstream body) |

On timeout the router does *not* retry the other model tier. That would
double an already long wait. It falls back only on fast failures such as a
missing model.
