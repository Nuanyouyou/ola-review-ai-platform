from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.build_vectorstore import ALL_REVIEWS_COLLECTION
from src.evaluate_retrieval_v2 import (
    V2_GOLD_ANNOTATION_POOL_CSV_PATH,
    V2_GOLD_QRELS_JSON_PATH,
    load_gold_qrels_from_csv,
    load_v2_ablation_queries,
    run_retrieval_ablation_v2,
    write_ablation_outputs,
)


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    configure_stdout()
    parser = argparse.ArgumentParser(
        description="Evaluate V2.1 retrieval strategies against human-annotated Gold Qrels CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=V2_GOLD_ANNOTATION_POOL_CSV_PATH,
        help="Path to human-annotated retrieval_gold_annotation_pool_v2.csv",
    )
    parser.add_argument(
        "--collection",
        default=ALL_REVIEWS_COLLECTION,
        help="Chroma collection to evaluate (default: ola_all_reviews)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT_DIR / "reports" / "retrieval_gold_eval_v2_results.json",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=ROOT_DIR / "reports" / "retrieval_gold_eval_v2_report_zh.md",
    )
    args = parser.parse_args()

    qrels = load_gold_qrels_from_csv(args.csv)
    annotated_pairs = sum(len(v) for v in qrels.values())
    if annotated_pairs == 0:
        print(
            json.dumps(
                {
                    "status": "no_annotations_found",
                    "csv": str(args.csv),
                    "message": (
                        "Fill the `human_relevance_grade` column with 0, 1, or 2 in "
                        f"{args.csv} before running Gold Qrels evaluation."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    V2_GOLD_QRELS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    V2_GOLD_QRELS_JSON_PATH.write_text(
        json.dumps(qrels, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    all_queries = load_v2_ablation_queries()
    annotated_queries = [q for q in all_queries if q["query_id"] in qrels]

    payload = run_retrieval_ablation_v2(
        queries=annotated_queries,
        collection_name=args.collection,
        gold_qrels=qrels,
    )
    payload["annotated_query_ids"] = [q["query_id"] for q in annotated_queries]
    payload["annotated_pairs"] = annotated_pairs
    write_ablation_outputs(
        payload,
        json_path=args.output_json,
        report_path=args.output_md,
        pool_csv_path=None,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "annotated_queries": len(qrels),
                "annotated_pairs": annotated_pairs,
                "saved_qrels": str(V2_GOLD_QRELS_JSON_PATH),
                "output_json": str(args.output_json),
                "output_md": str(args.output_md),
                "summary_by_strategy": payload["summary_by_strategy"],
                "deltas_vs_dense": payload["deltas_vs_dense"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
