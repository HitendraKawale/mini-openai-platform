import argparse

import run_eval


def result(latency, cost, cached=False, served_by="claude-haiku-5-5", fallback=False):
    return {
        "hit_rank": 1, "latency_seconds": latency, "cost_usd": cost, "cached": cached,
        "served_by": served_by, "fallback_used": fallback, "judge_score": 4,
    }


def test_summary_excludes_cached_answers_from_latency_and_cost():
    summary = run_eval.summarize(
        [result(2.0, 0.00002), result(4.0, 0.00004), result(0.05, 0.0, cached=True)], top_k=3
    )

    assert summary["cached_answers"] == 1
    assert summary["median_latency_seconds"] == 3.0
    assert summary["cost_per_1k_answers_usd"] == 0.03


def test_summary_reports_fallbacks_and_who_served():
    summary = run_eval.summarize(
        [result(1.0, 0.0001), result(1.0, 0.0, served_by="llama3.2:3b", fallback=True)], top_k=3
    )

    assert summary["fallbacks"] == 1
    assert summary["served_by"] == ["claude-haiku-5-5", "llama3.2:3b"]


def test_unknown_price_leaves_cost_out_instead_of_guessing():
    summary = run_eval.summarize([result(1.0, None, served_by="gpt-5.5")], top_k=3)

    assert "cost_per_1k_answers_usd" not in summary


def test_unparsable_judge_output_fails_a_requested_gate():
    args = argparse.Namespace(min_hit_rate=0, min_mrr=0, min_answer_score=3.5, retrieval_only=False)
    summary = {"hit_rate": 1.0, "mrr": 1.0, "unparsed_judge_responses": 2, "avg_answer_score": 5}

    assert run_eval.gate_failures(summary, args) == ["2 judge responses had no 1-5 score"]
