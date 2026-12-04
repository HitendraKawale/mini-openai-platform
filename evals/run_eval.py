#!/usr/bin/env python3
"""RAG evaluation harness with quality gates.

Uploads the eval corpus, runs every golden question against the RAG
service, and grades the results:

- retrieval: hit rate (recall@k) and mean reciprocal rank, judged by
  whether retrieved chunks contain the expected phrases
- answers (optional, requires the LLM): an LLM judge scores 1-5 how well
  each generated answer agrees with the golden reference answer. This is
  reference agreement, not a grounding/faithfulness check, and the judge
  is served by the same local models that wrote the answers

Exits non-zero when any metric falls below its threshold, so it can be
used as a CI quality gate:

    python evals/run_eval.py --retrieval-only --top-k 1 --min-hit-rate 0.8

--models runs the generation pass once per model and prints a comparison of
answer score, latency and cost. Hosted models use ANTHROPIC_API_KEY /
OPENAI_API_KEY from this shell when set, sent as the caller's own key:

    python evals/run_eval.py --skip-upload --models phi3:latest,claude-haiku-5-5
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

from metrics import find_hit_rank, hit_rate, mean_reciprocal_rank

EVALS_DIR = Path(__file__).resolve().parent

JUDGE_PROMPT_TEMPLATE = """You are grading the answer of a question-answering system.

Question:
{query}

Reference answer:
{reference}

System answer:
{answer}

Score how well the system answer agrees with the reference answer on a scale of 1 to 5:
5 = fully consistent with the reference
3 = partially correct or incomplete
1 = wrong, contradictory, or refuses to answer

Reply with only a single integer from 1 to 5.

Score:"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the RAG evaluation harness")
    parser.add_argument("--base-url", default="http://localhost:8003",
                        help="rag-service base URL")
    parser.add_argument("--llm-url", default="http://localhost:8001",
                        help="llm-service base URL (used for the judge)")
    parser.add_argument("--golden", default=str(EVALS_DIR / "golden.jsonl"))
    parser.add_argument("--corpus", default=str(EVALS_DIR / "corpus"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip generation and judging (no LLM needed)")
    parser.add_argument("--skip-upload", action="store_true",
                        help="assume the corpus is already indexed")
    parser.add_argument("--min-hit-rate", type=float, default=0.0)
    parser.add_argument("--min-mrr", type=float, default=0.0)
    parser.add_argument("--min-answer-score", type=float, default=0.0,
                        help="minimum average LLM-judge score (1-5 scale)")
    parser.add_argument("--models", default="",
                        help="comma-separated models to compare; default lets the router pick")
    parser.add_argument("--report", default=str(EVALS_DIR / "report.json"))
    parser.add_argument("--timeout", type=float, default=180.0)
    return parser.parse_args()


def load_golden(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def upload_corpus(client: httpx.Client, base_url: str, corpus_dir: str) -> None:
    corpus_path = Path(corpus_dir)
    files = sorted(p for p in corpus_path.iterdir() if p.is_file())
    if not files:
        raise SystemExit(f"No corpus files found in {corpus_dir}")

    for path in files:
        response = client.post(
            f"{base_url}/documents/upload",
            files={"file": (path.name, path.read_bytes(), "text/plain")},
        )
        response.raise_for_status()
        data = response.json()
        print(f"  uploaded {path.name}: {data['chunk_count']} chunks")


def judge_answer(client: httpx.Client, llm_url: str, query: str,
                 reference: str, answer: str) -> int | None:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=query, reference=reference, answer=answer
    )
    response = client.post(
        f"{llm_url}/generate",
        json={
            "prompt": prompt,
            "max_new_tokens": 8,
            "temperature": 0.0,
        },
    )
    response.raise_for_status()
    text = response.json()["generated_text"]

    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None


def provider_key_headers() -> dict[str, str]:
    """This shell's provider keys, sent the way the UI sends a visitor's key."""
    headers = {}
    if os.environ.get("ANTHROPIC_API_KEY"):
        headers["X-Anthropic-Api-Key"] = os.environ["ANTHROPIC_API_KEY"]
    if os.environ.get("OPENAI_API_KEY"):
        headers["X-OpenAI-Api-Key"] = os.environ["OPENAI_API_KEY"]
    return headers


def run_pass(client: httpx.Client, args: argparse.Namespace, golden: list[dict],
             model: str | None) -> list[dict]:
    endpoint = "/retrieve" if args.retrieval_only else "/query"
    label = f" with {model}" if model else ""
    print(f"\nRunning {len(golden)} golden queries against {endpoint}{label}")

    results = []
    for item in golden:
        started = time.perf_counter()
        response = client.post(
            f"{args.base_url}{endpoint}",
            json={"query": item["query"], "top_k": args.top_k, "model": model},
            headers=provider_key_headers(),
        )
        response.raise_for_status()
        elapsed = time.perf_counter() - started
        data = response.json()

        source_texts = [s["text"] for s in data["sources"]]
        rank = find_hit_rank(source_texts, item["expected_phrases"])

        result = {
            "id": item["id"],
            "query": item["query"],
            "hit_rank": rank,
            "latency_seconds": round(elapsed, 4),
        }

        if not args.retrieval_only:
            result.update(
                answer=data["answer"],
                served_by=data.get("model"),
                cost_usd=data.get("cost_usd"),
                fallback_used=bool((data.get("routing") or {}).get("fallback_used")),
                cached=data.get("cached", False),
                judge_score=judge_answer(
                    client, args.llm_url, item["query"], item["reference_answer"], data["answer"]
                ),
            )

        results.append(result)
        rank_label = f"rank {rank}" if rank else "MISS"
        judge_label = (
            f"  judge {result['judge_score']}/5" if result.get("judge_score") is not None else ""
        )
        print(f"  {item['id']}  {rank_label:7}{judge_label}  {item['query']}")
    return results


def summarize(results: list[dict], top_k: int) -> dict:
    ranks = [r["hit_rank"] for r in results]
    summary = {
        "queries": len(results),
        "top_k": top_k,
        "hit_rate": round(hit_rate(ranks), 4),
        "mrr": round(mean_reciprocal_rank(ranks), 4),
    }

    # Cached answers skip generation, so they would flatter latency and cost.
    fresh = [r for r in results if not r.get("cached")]
    summary["cached_answers"] = len(results) - len(fresh)
    if fresh:
        summary["median_latency_seconds"] = round(
            statistics.median(r["latency_seconds"] for r in fresh), 4
        )

    judge_scores = [r["judge_score"] for r in results if r.get("judge_score") is not None]
    unparsed = sum(1 for r in results if "judge_score" in r and r["judge_score"] is None)
    if judge_scores:
        summary["avg_answer_score"] = round(sum(judge_scores) / len(judge_scores), 4)
    if unparsed:
        summary["unparsed_judge_responses"] = unparsed

    if fresh and "cost_usd" in fresh[0]:
        costs = [r["cost_usd"] for r in fresh]
        summary["fallbacks"] = sum(1 for r in fresh if r["fallback_used"])
        summary["served_by"] = sorted({r["served_by"] for r in fresh if r["served_by"]})
        if all(c is not None for c in costs):
            summary["cost_per_1k_answers_usd"] = round(1000 * sum(costs) / len(costs), 4)
    return summary


def print_comparison(summaries: dict[str, dict]) -> None:
    print(f"\n{'model':<22}{'answer score':>14}{'median s':>10}{'$ / 1k':>10}{'fallbacks':>11}  served by")
    for model, s in summaries.items():
        cost = s.get("cost_per_1k_answers_usd")
        print(
            f"{model:<22}{s.get('avg_answer_score', '-'):>14}"
            f"{s.get('median_latency_seconds', '-'):>10}"
            f"{'-' if cost is None else cost:>10}"
            f"{s.get('fallbacks', '-'):>11}  {', '.join(s.get('served_by', []))}"
        )
        if s["cached_answers"]:
            print(f"  note: {s['cached_answers']} cached answers excluded from latency and cost")


def gate_failures(summary: dict, args: argparse.Namespace) -> list[str]:
    failures = []
    if summary["hit_rate"] < args.min_hit_rate:
        failures.append(f"hit_rate {summary['hit_rate']} < min {args.min_hit_rate}")
    if summary["mrr"] < args.min_mrr:
        failures.append(f"mrr {summary['mrr']} < min {args.min_mrr}")
    if args.min_answer_score > 0 and not args.retrieval_only:
        if summary.get("unparsed_judge_responses"):
            failures.append(f"{summary['unparsed_judge_responses']} judge responses had no 1-5 score")
        elif summary.get("avg_answer_score", 0.0) < args.min_answer_score:
            failures.append(
                f"avg_answer_score {summary.get('avg_answer_score')} < min {args.min_answer_score}"
            )
    return failures


def main() -> int:
    args = parse_args()
    golden = load_golden(args.golden)
    models = [m.strip() for m in args.models.split(",") if m.strip()] or [None]
    if args.retrieval_only and models != [None]:
        raise SystemExit("--models compares generated answers; drop --retrieval-only")

    passes = {}
    with httpx.Client(timeout=args.timeout) as client:
        if not args.skip_upload:
            print(f"Uploading corpus from {args.corpus}")
            upload_corpus(client, args.base_url, args.corpus)
        for model in models:
            results = run_pass(client, args, golden, model)
            passes[model or "auto"] = {"summary": summarize(results, args.top_k), "results": results}

    if len(passes) == 1:
        report = next(iter(passes.values()))
        print(f"\nSummary: {json.dumps(report['summary'])}")
    else:
        report = {"models": passes}
        print_comparison({m: p["summary"] for m, p in passes.items()})
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written to {args.report}")

    failures = [f"{m}: {f}" for m, p in passes.items() for f in gate_failures(p["summary"], args)]
    if failures:
        print("\nQUALITY GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nQuality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
