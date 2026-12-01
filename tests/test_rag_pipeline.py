import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.build_vectorstore import ALL_REVIEWS_COLLECTION
from src.rag_pipeline import (
    PHASE6_EXAMPLE_QUERIES,
    build_grounded_summary_payload,
    run_grounded_rag_summary,
    write_rag_summary_examples,
)


SAMPLE_REVIEWS = [
    {
        "review_id": "r1",
        "review_description": "Driver cancelled the ride.",
        "rating": 1,
        "sentiment_label": "negative",
        "topic_id": 1,
        "topic_name": "Topic 1: ride / driver / drivers",
        "similarity": 0.93,
    }
]


class RagPipelineTests(unittest.TestCase):
    def test_pipeline_returns_retrieved_reviews_and_summary_with_mock_retrieval(self):
        calls = []

        def fake_retrieval(query, collection_name=ALL_REVIEWS_COLLECTION, top_k=5, filters=None):
            calls.append((query, collection_name, top_k, filters))
            return SAMPLE_REVIEWS

        result = run_grounded_rag_summary(
            "driver cancelled my ride",
            collection_name=ALL_REVIEWS_COLLECTION,
            top_k=5,
            retrieval_fn=fake_retrieval,
        )

        self.assertEqual(calls, [("driver cancelled my ride", ALL_REVIEWS_COLLECTION, 5, None)])
        self.assertEqual(result["query"], "driver cancelled my ride")
        self.assertEqual(result["collection_name"], ALL_REVIEWS_COLLECTION)
        self.assertEqual(result["top_k"], 5)
        self.assertEqual(result["retrieved_reviews"], SAMPLE_REVIEWS)
        self.assertEqual(result["generation_mode"], "mock")
        self.assertIn("summary", result)
        self.assertEqual(result["summary"]["generation_mode"], "mock")
        self.assertFalse(result["summary"]["grounding_checks"]["api_called"])

    def test_fixed_examples_cover_required_business_scenarios(self):
        queries = [item["query"] for item in PHASE6_EXAMPLE_QUERIES]
        combined = " ".join(queries).lower()

        self.assertGreaterEqual(len(PHASE6_EXAMPLE_QUERIES), 5)
        self.assertIn("driver", combined)
        self.assertTrue("refund" in combined or "payment" in combined)
        self.assertTrue("login" in combined or "app" in combined)
        self.assertIn("support", combined)
        self.assertTrue("positive" in combined or "good" in combined or "smooth" in combined)

    def test_payload_can_be_written_as_examples_json_with_required_fields(self):
        examples = [
            run_grounded_rag_summary(
                "driver cancelled my ride",
                retrieval_fn=lambda query, collection_name=ALL_REVIEWS_COLLECTION, top_k=5, filters=None: SAMPLE_REVIEWS,
            )
        ]
        payload = build_grounded_summary_payload(examples)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "rag_summary_examples.json"
            write_rag_summary_examples(payload, output_path)
            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(saved["phase"], "Phase 6")
        self.assertIn("examples", saved)
        example = saved["examples"][0]
        required = {
            "query",
            "collection_name",
            "top_k",
            "retrieved_reviews",
            "generated_summary",
            "evidence_used",
            "limitations",
            "warnings",
            "grounding_checks",
            "generation_mode",
        }
        self.assertTrue(required.issubset(set(example)))

    def test_source_does_not_import_agent_or_streamlit(self):
        pipeline_source = (ROOT_DIR / "src" / "rag_pipeline.py").read_text(encoding="utf-8")
        summarizer_source = (ROOT_DIR / "src" / "llm_summarizer.py").read_text(encoding="utf-8")
        import_lines = [
            line.strip().lower()
            for line in f"{pipeline_source}\n{summarizer_source}".splitlines()
            if line.strip().startswith(("import ", "from "))
        ]
        combined = "\n".join(import_lines)

        self.assertNotIn("streamlit", combined)
        self.assertNotIn("agentexecutor", combined)
        self.assertNotIn("agent_tools", combined)


if __name__ == "__main__":
    unittest.main()
