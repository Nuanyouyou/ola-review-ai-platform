from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.langgraph_analyst import (
    AGENT_TYPE,
    LangGraphAIAnalyst,
    OPENAI_TOOL_SCHEMAS,
    StructuredAnalystDraft,
    evaluate_draft_grounding,
    redact_sensitive_text,
)


FAKE_EVIDENCE_BY_KEYWORD = {
    "driver": [
        {
            "review_id": "rev-driver-1",
            "review_description": "Driver cancelled my ride twice without notice.",
            "rating": 1,
            "sentiment_label": "negative",
            "topic_name": "Topic 1: ride / driver / drivers",
            "similarity": 0.92,
        },
        {
            "review_id": "rev-driver-2",
            "review_description": "Driver asked destination and cancelled ride.",
            "rating": 1,
            "sentiment_label": "negative",
            "topic_name": "Topic 1: ride / driver / drivers",
            "similarity": 0.88,
        },
    ],
    "refund": [
        {
            "review_id": "rev-refund-1",
            "review_description": "Charged extra cancellation fee and no refund received.",
            "rating": 1,
            "sentiment_label": "negative",
            "topic_name": "Topic 0: service / bad / customer",
            "similarity": 0.89,
        },
        {
            "review_id": "rev-refund-mixed-pos",
            "review_description": "Good app overall but refund took two days.",
            "rating": 5,
            "sentiment_label": "positive",
            "topic_name": "",
            "similarity": 0.71,
        },
    ],
}


def fake_retrieval_fn(query: str, *, collection_name="ola_all_reviews", top_k=5, strategy="hybrid_rerank_filter"):
    lowered = query.lower()
    if "refund" in lowered or "payment" in lowered or "退款" in lowered or "扣费" in lowered:
        items = FAKE_EVIDENCE_BY_KEYWORD["refund"][:top_k]
    else:
        items = FAKE_EVIDENCE_BY_KEYWORD["driver"][:top_k]
    return {
        "query": query,
        "collection_name": collection_name,
        "strategy": strategy,
        "top_k": top_k,
        "applied_filters": {},
        "reranker_applied": True,
        "warnings": [],
        "results": items,
    }


class FakeOpenAIClient:
    """Deterministic OpenAI-compatible stub returning native tool_calls then structured JSON."""

    def __init__(self, *, fail_with_secret: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail_with_secret = fail_with_secret
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail_with_secret:
            raise RuntimeError("Upstream error with sk-supersecret1234567890 token")

        if "tools" in kwargs:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="get_negative_topics",
                                        arguments=json.dumps({"top_n": 5}),
                                    ),
                                ),
                                SimpleNamespace(
                                    id="call_2",
                                    function=SimpleNamespace(
                                        name="search_reviews_v2",
                                        arguments=json.dumps(
                                            {
                                                "query": "driver cancelled my ride",
                                                "collection_name": "ola_all_reviews",
                                                "top_k": 2,
                                                "strategy": "hybrid_rerank_filter",
                                            }
                                        ),
                                    ),
                                ),
                            ],
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=35, total_tokens=155),
            )

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "summary": "Based on the retrieved top-2 reviews, drivers cancelling rides is reported in rev-driver-1 and rev-driver-2.",
                                "key_findings": [
                                    "rev-driver-1 reports repeated driver cancellations without notice.",
                                    "rev-driver-2 reports cancellation after asking destination.",
                                ],
                                "cited_review_ids": ["rev-driver-1", "rev-driver-2"],
                                "recommendations": ["Audit driver cancellation penalties."],
                                "limitations": ["Limited to top-2 retrieved reviews."],
                                "warnings": [],
                            },
                            ensure_ascii=False,
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=210, completion_tokens=80, total_tokens=290),
        )


class LangGraphAnalystTests(unittest.TestCase):
    def test_graph_compiles_with_expected_nodes_and_openai_tool_schemas(self):
        agent = LangGraphAIAnalyst(retrieval_fn=fake_retrieval_fn)
        graph_nodes = set(agent.graph.get_graph().nodes.keys())
        for expected in (
            "plan_and_select_tools",
            "execute_tools",
            "synthesize_answer",
            "grounding_guard",
            "revise_answer",
            "finalize_response",
        ):
            self.assertIn(expected, graph_nodes)
        self.assertGreaterEqual(len(OPENAI_TOOL_SCHEMAS), 6)

    def test_compound_comparison_executes_multiple_tools_in_single_turn(self):
        agent = LangGraphAIAnalyst(retrieval_fn=fake_retrieval_fn)
        result = agent.run(
            "对比司机取消订单和支付退款两类投诉的占比与典型证据，并给出改进优先级",
            thread_id="t-compound",
        )
        self.assertEqual(result["agent_type"], AGENT_TYPE)
        self.assertEqual(result["framework"], "langgraph")
        self.assertTrue(result["is_stateful_agent"])
        self.assertFalse(result["external_api_called"])
        tool_names = [t["tool_name"] for t in result["tool_calls_trace"]]
        self.assertIn("get_negative_topics", tool_names)
        self.assertGreaterEqual(tool_names.count("search_reviews_v2"), 2)
        self.assertGreaterEqual(len(result["evidence"]), 3)
        self.assertTrue(result["guard_verdict"]["passed"])
        self.assertIn("total_ms", result["node_timings_ms"])

    def test_multi_turn_memory_resolves_followup_query_via_checkpointer(self):
        agent = LangGraphAIAnalyst(retrieval_fn=fake_retrieval_fn)
        turn1 = agent.run("总结支付退款相关投诉证据", thread_id="t-memory")
        turn2 = agent.run("刚才提到的里面，具体有哪些跟取消订单扣费有关？", thread_id="t-memory")

        self.assertEqual(turn1["turn_index"], 1)
        self.assertEqual(turn2["turn_index"], 2)
        self.assertIn("支付退款", turn2["resolved_query"])
        self.assertIn("follow-up:", turn2["resolved_query"])
        self.assertTrue(turn2["tool_calls_trace"])
        self.assertTrue(turn2["guard_verdict"]["passed"])

    def test_self_correction_conditional_edge_repairs_hallucinated_draft(self):
        def hallucinated_draft(_state):
            return StructuredAnalystDraft(
                summary="All users always suffer from refund delays and rev-fake-999 confirms 100% failure.",
                key_findings=["Most users never receive refunds."],
                cited_review_ids=["rev-refund-1", "rev-fake-999"],
                recommendations=["Fix refunds."],
                limitations=[],
                warnings=[],
            )

        agent = LangGraphAIAnalyst(
            retrieval_fn=fake_retrieval_fn,
            draft_override_fn=hallucinated_draft,
        )
        result = agent.run("refund payment issue extra charge", thread_id="t-self-correct", max_retries=2)

        self.assertTrue(result["self_corrected"])
        self.assertEqual(result["retry_count"], 1)
        self.assertTrue(result["guard_verdict"]["passed"])
        self.assertEqual(result["guard_verdict"]["invalid_evidence_ids"], [])
        self.assertEqual(result["guard_verdict"]["unsupported_claim_patterns"], [])
        self.assertFalse(result["guard_verdict"]["missing_mixed_evidence_warning"])
        self.assertNotIn("rev-fake-999", result["structured_response"]["cited_review_ids"])
        self.assertIn("rev-refund-1", result["structured_response"]["cited_review_ids"])
        self.assertIn("revise_answer", result["node_timings_ms"])

    def test_out_of_scope_query_skips_tools_and_returns_safe_fallback(self):
        agent = LangGraphAIAnalyst(retrieval_fn=fake_retrieval_fn)
        result = agent.run("今天广州天气怎么样？", thread_id="t-unknown")

        self.assertEqual(result["tool_calls_trace"], [])
        self.assertEqual(result["evidence"], [])
        self.assertFalse(result["external_api_called"])
        self.assertIn("Ola", result["answer"])
        self.assertNotIn("execute_tools", result["node_timings_ms"])

    def test_native_api_tool_calling_and_opt_in_safety_gate(self):
        fake_client = FakeOpenAIClient()
        agent = LangGraphAIAnalyst(
            retrieval_fn=fake_retrieval_fn,
            llm_client_factory=lambda _cfg: fake_client,
        )

        # Gate 1: mode="api" WITHOUT allow_external_api=True MUST NOT invoke LLM client
        blocked = agent.run(
            "Compare driver cancellation with topic counts",
            thread_id="t-api-blocked",
            mode="api",
            allow_external_api=False,
        )
        self.assertFalse(blocked["external_api_called"])
        self.assertEqual(len(fake_client.calls), 0)
        self.assertTrue(any("allow_external_api" in w for w in blocked["warnings"]))

        # Gate 2: mode="api" WITH allow_external_api=True executes native tool_calls + Pydantic synthesis
        allowed = agent.run(
            "Compare driver cancellation with topic counts",
            thread_id="t-api-allowed",
            mode="api",
            allow_external_api=True,
        )
        self.assertTrue(allowed["external_api_called"])
        self.assertEqual(len(fake_client.calls), 2)
        self.assertEqual(allowed["token_usage"]["total_tokens"], 445)
        self.assertEqual(
            [t["tool_name"] for t in allowed["tool_calls_trace"]],
            ["get_negative_topics", "search_reviews_v2"],
        )
        self.assertTrue(allowed["guard_verdict"]["passed"])

    def test_api_failure_redacts_secret_and_falls_back_cleanly(self):
        failing_client = FakeOpenAIClient(fail_with_secret=True)
        agent = LangGraphAIAnalyst(
            retrieval_fn=fake_retrieval_fn,
            llm_client_factory=lambda _cfg: failing_client,
        )
        result = agent.run(
            "driver cancelled my ride",
            thread_id="t-api-fail",
            mode="api",
            allow_external_api=True,
        )
        combined = json.dumps(result, ensure_ascii=False)
        self.assertNotIn("sk-supersecret1234567890", combined)
        self.assertIn("[REDACTED]", combined)
        self.assertTrue(result["guard_verdict"]["passed"])
        self.assertEqual(redact_sensitive_text("Bearer abcdefgh123456"), "Bearer [REDACTED]")

    def test_evaluate_draft_grounding_detects_all_failure_types(self):
        bad_draft = StructuredAnalystDraft(
            summary="",
            key_findings=["All users hate this"],
            cited_review_ids=["ghost-id"],
            warnings=[],
            limitations=[],
        )
        verdict = evaluate_draft_grounding(bad_draft, FAKE_EVIDENCE_BY_KEYWORD["refund"])
        self.assertFalse(verdict.passed)
        self.assertTrue(verdict.empty_answer)
        self.assertEqual(verdict.invalid_evidence_ids, ["ghost-id"])
        self.assertTrue(verdict.unsupported_claim_patterns)
        self.assertTrue(verdict.missing_mixed_evidence_warning)


if __name__ == "__main__":
    unittest.main()
