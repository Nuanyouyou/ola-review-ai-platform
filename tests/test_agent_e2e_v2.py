from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from src.evaluate_agent_e2e import (
    evaluate_with_llm_judge,
    load_e2e_eval_cases,
    run_agent_e2e_evaluation,
    write_agent_e2e_outputs,
)
from src.langgraph_analyst import LangGraphAIAnalyst
from src.observability import (
    TraceLogger,
    build_trace_record,
    estimate_token_cost_usd,
    summarize_traces,
)


def _fake_retrieval_fn(query: str, *, collection_name="ola_all_reviews", top_k=5, strategy="hybrid_rerank_filter"):
    lowered = query.lower()
    if "good" in lowered or "smooth" in lowered or "polite" in lowered or "positive" in lowered or "好评" in lowered:
        items = [
            {
                "review_id": "pos-1",
                "review_description": "Good smooth ride and polite driver.",
                "rating": 5,
                "sentiment_label": "positive",
                "similarity": 0.91,
                "rerank_score": 0.95,
            }
        ]
    else:
        items = [
            {
                "review_id": f"neg-{abs(hash(query)) % 1000}",
                "review_description": f"Complaint review matching {query}.",
                "rating": 1,
                "sentiment_label": "negative",
                "similarity": 0.87,
                "rerank_score": 0.92,
            }
        ]
    return {
        "query": query,
        "collection_name": collection_name,
        "strategy": strategy,
        "top_k": top_k,
        "applied_filters": {},
        "reranker_applied": True,
        "warnings": [],
        "results": items[:top_k],
    }


class FakeJudgeClient:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        if self.fail:
            raise RuntimeError("Judge timeout sk-secretjudge1234567890")
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "faithfulness": 0.95,
                                "answer_relevance": 0.90,
                                "context_utilization": 0.88,
                                "rationale": "Grounded in retrieved evidence with transparent caveats.",
                            }
                        )
                    )
                )
            ]
        )


class AgentE2EAndObservabilityTests(unittest.TestCase):
    def test_cost_estimation_and_trace_logger_roundtrip(self):
        self.assertEqual(estimate_token_cost_usd({"prompt_tokens": 1000, "completion_tokens": 500}, external_api_called=False), 0.0)
        paid = estimate_token_cost_usd(
            {"prompt_tokens": 1000, "completion_tokens": 500},
            model_name="deepseek-chat",
            external_api_called=True,
        )
        self.assertGreater(paid, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "traces.jsonl"
            logger = TraceLogger(log_path)
            agent = LangGraphAIAnalyst(retrieval_fn=_fake_retrieval_fn, trace_logger=logger)
            res = agent.run("对比司机取消订单和支付退款两类投诉的占比与证据", thread_id="t-obs")
            self.assertTrue(res["trace_id"].startswith("lg-"))

            traces = logger.read_traces()
            self.assertEqual(len(traces), 1)
            self.assertEqual(traces[0].trace_id, res["trace_id"])
            self.assertGreaterEqual(traces[0].tool_count, 3)
            self.assertEqual(traces[0].estimated_cost_usd, 0.0)

            summary = logger.summarize()
            self.assertEqual(summary["total_traces"], 1)
            self.assertEqual(summary["guard_pass_rate"], 1.0)
            self.assertEqual(summary["external_api_calls"], 0)

    def test_e2e_query_set_has_30_cases_covering_all_6_categories(self):
        cases = load_e2e_eval_cases()
        self.assertEqual(len(cases), 30)
        categories = {c["category"] for c in cases}
        self.assertEqual(
            categories,
            {
                "single_aspect_rag",
                "multi_tool_compound",
                "multi_turn_memory",
                "analytics_governance",
                "self_correction_fault_injection",
                "out_of_scope_refusal",
            },
        )

    def test_llm_judge_parses_structured_scores_and_redacts_errors(self):
        ok = evaluate_with_llm_judge(
            query="refund issue",
            answer="Grounded refund summary.",
            evidence=[{"review_id": "r1", "rating": 1, "sentiment_label": "negative", "review_description": "no refund"}],
            warnings=[],
            llm_client_factory=lambda _cfg: FakeJudgeClient(fail=False),
        )
        self.assertTrue(ok["executed"])
        self.assertAlmostEqual(ok["scores"]["faithfulness"], 0.95)

        err = evaluate_with_llm_judge(
            query="refund issue",
            answer="Grounded refund summary.",
            evidence=[],
            warnings=[],
            llm_client_factory=lambda _cfg: FakeJudgeClient(fail=True),
        )
        self.assertFalse(err["executed"])
        self.assertNotIn("sk-secretjudge1234567890", err["error"])
        self.assertIn("[REDACTED]", err["error"])

    def test_e2e_evaluation_runner_with_injected_retrieval_and_report_export(self):
        all_cases = load_e2e_eval_cases()
        # Pick representative cases from every single category including paired Turn-1 + Turn-2
        selected_ids = {
            "e2e_01_single_driver_cancel",
            "e2e_05_single_positive_smooth",
            "e2e_07_compound_cancel_vs_refund_zh",
            "e2e_13_multiturn_s1_turn1_zh",
            "e2e_14_multiturn_s1_turn2_zh",
            "e2e_22_analytics_models_en",
            "e2e_25_self_correction_fake_citation",
            "e2e_27_refusal_weather_zh",
        }
        subset = [c for c in all_cases if c["case_id"] in selected_ids]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            trace_path = tmp_dir / "e2e_traces.jsonl"
            payload = run_agent_e2e_evaluation(
                cases=subset,
                trace_log_path=trace_path,
                retrieval_fn=_fake_retrieval_fn,
            )
            self.assertEqual(payload["total_cases"], len(subset))
            self.assertEqual(payload["overall_pass_rate"], 1.0, payload["failed_cases"])
            self.assertEqual(payload["self_correction_recovery_rate"], 1.0)
            self.assertEqual(payload["refusal_accuracy"], 1.0)
            self.assertEqual(payload["multi_turn_memory_resolution_rate"], 1.0)
            self.assertEqual(payload["sensitive_leakage_count"], 0)
            self.assertFalse(payload["llm_judge_executed"])
            self.assertTrue(trace_path.exists())

            jpath = tmp_dir / "e2e.json"
            mpath = tmp_dir / "e2e.md"
            write_agent_e2e_outputs(payload, json_path=jpath, report_path=mpath)
            self.assertTrue(jpath.exists())
            self.assertTrue(mpath.exists())
            self.assertIn("overall_pass_rate", mpath.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
