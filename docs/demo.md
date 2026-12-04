# Live demo guide

A five-minute walkthrough. Every step has been run on the reference
machine (M1, 16 GB). Numbers in brackets are what to expect.

## Before the call (10 minutes ahead)

```bash
ollama serve                    # if the menu-bar app is not running
make up                         # preflight + build + wait for healthy
make verify-up && make verify   # optional dress rehearsal: 7/7 PASS
make up                         # back to your normal collections
```

Warm both models so the first answer is not a cold load. Click both chat
examples once, then refresh the page. Close other heavy apps, because the
two models plus Docker use about 8 GB.

Have open: the UI at http://localhost:8080, this repo in an editor at
`services/rag-service/app/services/semantic_cache.py`, and a terminal.

## The script

**1. The one-liner (20 s).** "A self-hosted, OpenAI-compatible API: chat,
embeddings and RAG on local models, as five FastAPI services behind a gateway.
The official OpenAI SDK works against it. I'll show three things it does
beyond a basic RAG demo."

**2. Model routing (60 s).** Chat tab → click *What is the capital of France?*
→ `llama3.2:3b · routed small · difficulty 0.05` [~2.5 s]. Click the sky/sunset
prompt → `phi3 · routed large · difficulty 0.39` [~5 s]. Say: "A heuristic
scores length, reasoning words, multiple questions and code. No classifier, no
added latency, and every decision is explainable. Easy traffic goes to the
cheaper model."

**3. RAG with sources (60 s).** RAG tab → **+ docs** → select the three files in
`evals/corpus/`. Click *What does HNSW stand for?* [~3 s] and expand the
sources. Say: "Answers cite the exact chunks and similarity scores, so you can
see why it answered."

**4. Semantic cache (40 s).** Click the lowercase *what does HNSW stand for*
→ ⚡ `0.956 match of "What does HNSW stand for?"` [~0.05 s]. Say: "That's 50
milliseconds instead of 3 seconds, and it tells you which earlier question
it matched."

**5. The interesting part: when the cache would lie (60 s).** Click *too large*,
then *too small*. Both are generated. Say: "These two embed at 0.974 similarity,
above my 0.95 threshold. Before I measured this, the cache served the 'too
large' answer to the 'too small' question. Negations are worse at 0.99. So a
lexical guard now rejects any word swap or negation change. It costs some real
paraphrase hits, and I chose that trade deliberately." Show `same_question()`.

**5b. Hosted model on your own key (optional, 40 s).** Click **API keys**,
paste an Anthropic key, pick `claude-haiku-5-5` and ask the HNSW question
again. The answer is labelled "your key" with its cost, about $0.00003. Say:
"The same router can send hard prompts to a hosted model. The key stays in
this tab and goes with each request; the server never stores it. On the
golden set, Haiku answered in 0.8 s against 2.3 s locally, for $0.11 per
thousand answers."

**6. Engineering proof (40 s).** Terminal: `make test` (89 tests, about 3 s) and
mention the CI retrieval gate that fails the build on regressions, with PR #4
as the example. Optionally run `python examples/openai_sdk.py`.

## If something goes wrong

| Symptom | Likely cause | Fix live |
|---|---|---|
| Red dot in the header | gateway down | `make up` (about 20 s if images are built) |
| `502 Ollama is unavailable…` | Ollama not running or model missing | `ollama serve`; `ollama list` |
| `504 Generation timed out` | cold model under memory pressure | close apps, retry; call out that the error is the designed behaviour |
| `400 No documents have been indexed yet` | wrong collection or fresh volume | upload `evals/corpus/*.txt` |
| `429 … Retry in N seconds` | over 60 requests per minute | wait N seconds, or `RATE_LIMIT_REQUESTS=600 make up` |
| First answer noticeably slower | model cold-loading | expected; this is why you warm up first |

If the stack won't start at all, present from the screenshots in the README
and `docs/engineering-notes.md`. The story is the same.

## Questions you will probably get

**Why microservices for a laptop project?**
Each part has a different resource profile and failure mode. Embeddings are
CPU-bound PyTorch, generation is an external Ollama process, and retrieval
is I/O against Qdrant. Splitting them let me make `/retrieve` run in CI with
no LLM, and give each service its own health and readiness. For a team this
small in production I would merge the gateway and the RAG service. The cost is
network hops and five deployables.

**Why a heuristic router instead of a classifier?**
There are no labelled data and no latency budget for another model, and I
wanted decisions that are explainable in the response. Its weakness is that
a short but hard question ("prove P≠NP") routes small. Next step: log
decisions with user feedback, then train on that.

**Is the semantic cache safe?**
Not with similarity alone, as I measured (see step 5). With the guard it
blocks swaps and negations. It can still be fooled by an *added* qualifier
that changes meaning, which relies on the threshold (measured 0.825 for one
example, below the cutoff). A production version would verify candidates
with a cross-encoder, and scope the cache per tenant and per corpus version.

**Your retrieval scores are 1.0. Isn't that suspicious?**
Yes, and I say so in the README. The corpus is three short documents. At
top_k=3 every chunk is returned, so I moved the gate to top_k=1. It catches
breakage, such as chunking or embeddings changing, not fine ranking drift.
A real gate needs a larger, harder corpus.

**How do you know answers are grounded?**
The prompt instructs it, and sources are returned for inspection. The LLM
judge measures agreement with reference answers, not grounding, and I found
it noisy when I read the answers by hand. Real grounding checks would use
claim-level verification against the cited chunks.

**How do you handle users' API keys?**
The browser keeps the key in sessionStorage, so closing the tab clears it. It
rides on each request as a header through the gateway to the service that
calls the provider, which uses it for that one call. Nothing stores or logs
it; I grepped every service's logs after a live run. The gateway's own key is
never forwarded, malformed key headers are rejected before any call, and the
server's daily budget only counts the server's own key. The known gap: the
semantic cache can serve an answer generated on one visitor's key to another
visitor asking the same question.

**What was the hardest bug?**
Phi-3 asking for 55 GB. Ollama sizes the KV cache to the model's 128k
context unless told otherwise. A 2 GB model was reserving a 48 GiB cache.
The fix was one option (`num_ctx`), plus a regression test that asserts it
on every request.

**How would you scale it?**
Move the in-memory rate limiter and gateway cache to Redis so replicas share
them. Run generation on a GPU server such as vLLM, with continuous batching
and streaming. Batch embeddings. Add per-tenant collections in Qdrant. Add
an ingestion queue so uploads don't block requests.

**What would you do differently?**
Start with the eval set and the measurements. Two of the original README
claims (paraphrase caching and routing by default) turned out to be untrue
once measured.
