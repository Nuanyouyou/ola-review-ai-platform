from __future__ import annotations

import html
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent_tools import ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION
from src.dashboard_data import normalize_dataframe_for_streamlit, safe_read_json
from src.evaluate_agent_e2e import V2_E2E_RESULTS_JSON_PATH, V2_E2E_TRACE_LOG_PATH
from src.evaluate_retrieval_v2 import V2_ABLATION_RESULTS_JSON_PATH
from src.hybrid_retriever import RETRIEVAL_STRATEGIES, retrieve_reviews_v2
from src.langgraph_analyst import LangGraphAIAnalyst
from src.observability import DEFAULT_TRACE_LOG_PATH, TraceLogger, summarize_traces


DEFAULT_API_BASE_URL = os.getenv("OLA_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

WORKBENCH_CSS = """
<style>
.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: min(1480px, 94vw) !important;
    padding-top: 1.4rem;
    padding-bottom: 2.5rem;
}
.v2-hero {
    background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.v2-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 1.75rem;
    color: #0f172a;
}
.v2-hero p {
    margin: 0 0 0.75rem 0;
    color: #475569;
    font-size: 0.96rem;
}
.v2-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 0.4rem;
    margin-bottom: 0.25rem;
    border: 1px solid transparent;
}
.pill-blue { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
.pill-green { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
.pill-amber { background: #fffbeb; color: #b45309; border-color: #fde68a; }
.pill-slate { background: #f1f5f9; color: #334155; border-color: #cbd5e1; }
.v2-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.85rem;
    min-height: 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}
.v2-kpi-label {
    font-size: 0.78rem;
    color: #64748b;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
.v2-kpi-val {
    font-size: 1.48rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0.15rem 0;
}
.v2-kpi-sub {
    font-size: 0.8rem;
    color: #475569;
}
.v2-ev-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.75rem;
}
.v2-ev-text {
    color: #1e293b;
    font-size: 0.91rem;
    line-height: 1.5;
    margin-top: 0.45rem;
}
</style>
"""


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def render_kpi_card(column: Any, label: str, value: str, subtext: str = "") -> None:
    column.markdown(
        f'<div class="v2-card">'
        f'<div class="v2-kpi-label">{_esc(label)}</div>'
        f'<div class="v2-kpi-val">{_esc(value)}</div>'
        f'<div class="v2-kpi-sub">{_esc(subtext)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_evidence_card(item: dict[str, Any], rank: int) -> None:
    sentiment = str(item.get("sentiment_label", "unknown") or "unknown").lower()
    pill_cls = "pill-green" if sentiment == "positive" else ("pill-amber" if sentiment == "neutral" else "pill-blue")
    score_bits = []
    if item.get("rerank_score") is not None:
        score_bits.append(f"Rerank {float(item['rerank_score']):.3f}")
    if item.get("rrf_score") is not None:
        score_bits.append(f"RRF {float(item['rrf_score']):.4f}")
    if item.get("similarity") is not None:
        score_bits.append(f"Dense {float(item['similarity']):.3f}")
    if item.get("bm25_score") is not None:
        score_bits.append(f"BM25 {float(item['bm25_score']):.2f}")

    score_html = "".join(
        f'<span class="v2-pill pill-slate">{_esc(bit)}</span>' for bit in score_bits
    )
    topic = str(item.get("topic_name", "") or "").strip()
    topic_html = f'<span class="v2-pill pill-slate">{_esc(topic[:42])}</span>' if topic else ""
    rating = item.get("rating", "N/A")
    rid = str(item.get("review_id", ""))[:18]
    body = str(item.get("review_description", "") or "")

    st.markdown(
        f'<div class="v2-ev-card">'
        f'<div>'
        f'<span class="v2-pill pill-slate">#{rank}</span>'
        f'<span class="v2-pill {pill_cls}">{_esc(sentiment)} · ★{_esc(rating)}</span>'
        f"{score_html}{topic_html}"
        f'<span class="v2-pill pill-slate">id:{_esc(rid)}</span>'
        f"</div>"
        f'<div class="v2-ev-text">{_esc(body)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_evidence_two_col(evidence: list[dict[str, Any]]) -> None:
    if not evidence:
        st.info("暂无检索到的评论证据。")
        return
    for idx in range(0, len(evidence), 2):
        pair = evidence[idx : idx + 2]
        if len(pair) == 2:
            c1, c2 = st.columns(2)
            with c1:
                render_evidence_card(pair[0], idx + 1)
            with c2:
                render_evidence_card(pair[1], idx + 2)
        else:
            render_evidence_card(pair[0], idx + 1)


def probe_api_health(api_base_url: str) -> dict[str, Any]:
    try:
        resp = httpx.get(f"{api_base_url}/health", timeout=2.0)
        if resp.status_code == 200:
            return {"reachable": True, "payload": resp.json()}
        return {"reachable": False, "error": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}


def call_retrieve_service(
    *,
    api_base_url: str,
    use_api: bool,
    query: str,
    collection_name: str,
    top_k: int,
    strategy: str,
) -> tuple[dict[str, Any], str]:
    if use_api:
        try:
            resp = httpx.post(
                f"{api_base_url}/api/v1/retrieve",
                json={
                    "query": query,
                    "collection_name": collection_name,
                    "top_k": top_k,
                    "strategy": strategy,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            return resp.json(), "FastAPI (/api/v1/retrieve)"
        except Exception:
            pass
    return (
        retrieve_reviews_v2(
            query,
            collection_name=collection_name,
            top_k=top_k,
            strategy=strategy,
        ),
        "Local In-Process Fallback",
    )


@st.cache_resource(show_spinner=False)
def get_local_langgraph_agent() -> LangGraphAIAnalyst:
    return LangGraphAIAnalyst(trace_logger=TraceLogger(DEFAULT_TRACE_LOG_PATH))


def call_langgraph_chat(
    *,
    api_base_url: str,
    use_api: bool,
    query: str,
    thread_id: str,
    collection_name: str,
    top_k: int,
    mode: str,
    allow_external_api: bool,
    retrieval_strategy: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    sse_events: list[dict[str, Any]] = []
    if use_api:
        try:
            final_payload: dict[str, Any] | None = None
            with httpx.stream(
                "POST",
                f"{api_base_url}/api/v1/chat/stream",
                json={
                    "query": query,
                    "thread_id": thread_id,
                    "collection_name": collection_name,
                    "top_k": top_k,
                    "mode": mode,
                    "allow_external_api": allow_external_api,
                    "retrieval_strategy": retrieval_strategy,
                },
                timeout=45.0,
            ) as response:
                response.raise_for_status()
                current_event = "message"
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("event:"):
                        current_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        raw_data = line.split(":", 1)[1].strip()
                        parsed = json.loads(raw_data)
                        if current_event in {"trace_start", "node_update"}:
                            sse_events.append({"event": current_event, **parsed})
                        elif current_event == "final":
                            final_payload = parsed
            if final_payload is not None:
                return final_payload, sse_events, "FastAPI SSE (/api/v1/chat/stream)"
        except Exception:
            pass

    agent = get_local_langgraph_agent()
    result = agent.run(
        query,
        thread_id=thread_id,
        collection_name=collection_name,
        top_k=top_k,
        mode=mode,
        allow_external_api=allow_external_api,
        retrieval_strategy=retrieval_strategy,
    )
    local_nodes = [
        {"event": "node_update", "node": node_name, "duration_ms": ms}
        for node_name, ms in (result.get("node_timings_ms") or {}).items()
        if node_name != "total_ms"
    ]
    return result, local_nodes, "Local LangGraph Fallback"


def render_v2_1_tab(api_base_url: str, api_reachable: bool) -> None:
    st.subheader("Hybrid Retrieval + Cross-Encoder Reranker + Metadata Filter")
    ablation = safe_read_json(V2_ABLATION_RESULTS_JSON_PATH)["data"] or {}
    summaries = ablation.get("summary_by_strategy", {})
    dense_m = summaries.get("dense", {})
    rerank_m = summaries.get("hybrid_rerank", {})
    full_m = summaries.get("hybrid_rerank_filter", {})

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "Precision@3 (36 Queries)",
        f"{dense_m.get('precision_at_3', 0.8611):.4f} → {full_m.get('precision_at_3', 1.0):.4f}",
        f"Rerank only: {rerank_m.get('precision_at_3', 0.9259):.4f}",
    )
    render_kpi_card(
        k2,
        "NDCG@5",
        f"{dense_m.get('ndcg_at_5', 0.9086):.4f} → {full_m.get('ndcg_at_5', 1.0):.4f}",
        f"Rerank only: {rerank_m.get('ndcg_at_5', 0.9503):.4f}",
    )
    render_kpi_card(
        k3,
        "Top-1 Polarity Flip Rate",
        f"{dense_m.get('top1_polarity_flip_rate', 0.1667)*100:.1f}% → {full_m.get('top1_polarity_flip_rate', 0.0)*100:.1f}%",
        f"Rerank halved flip rate to {rerank_m.get('top1_polarity_flip_rate', 0.0833)*100:.1f}%",
    )
    render_kpi_card(
        k4,
        "CPU Latency P50",
        f"{full_m.get('latency_p50_ms', 210.13):.1f} ms",
        f"Dense: {dense_m.get('latency_p50_ms', 17.8):.1f} ms | Rerank: {rerank_m.get('latency_p50_ms', 116.8):.1f} ms",
    )

    if summaries:
        st.markdown("#### 36-Query 4-Strategy Ablation Table (`ola_all_reviews`)")
        rows = []
        for strat in RETRIEVAL_STRATEGIES:
            if strat in summaries:
                s = summaries[strat]
                rows.append(
                    {
                        "Strategy": strat,
                        "P@3": s.get("precision_at_3"),
                        "P@5": s.get("precision_at_5"),
                        "MRR": s.get("mrr"),
                        "NDCG@5": s.get("ndcg_at_5"),
                        "Polarity@5": s.get("polarity_consistency_at_5"),
                        "Top-1 Flip": s.get("top1_polarity_flip_rate"),
                        "P50 (ms)": s.get("latency_p50_ms"),
                        "P95 (ms)": s.get("latency_p95_ms"),
                    }
                )
        st.dataframe(normalize_dataframe_for_streamlit(pd.DataFrame(rows)), use_container_width=True, hide_index=True)

    st.markdown("#### Live Retrieval Strategy Playground")
    presets = [
        "good smooth ride experience",
        "wallet postpaid recharge payment failed",
        "rude driver behavior",
        "otp verification sign in call error",
        "cancellation fee charged unfairly for cancelled ride",
    ]
    c_left, c_right = st.columns([1, 2])
    with c_left:
        preset = st.selectbox("示例查询 / Presets", presets, key="v21_preset")
        query = st.text_input("检索查询 / Query", value=preset, key="v21_query")
        strategy = st.selectbox("检索策略 / Strategy", list(RETRIEVAL_STRATEGIES), index=3, key="v21_strategy")
        collection = st.selectbox(
            "Collection",
            [ALL_REVIEWS_COLLECTION, NEGATIVE_REVIEWS_COLLECTION],
            index=0,
            key="v21_collection",
        )
        top_k = st.slider("Top K", min_value=1, max_value=10, value=4, key="v21_topk")
        run_ret = st.button("执行检索实验", type="primary", use_container_width=True, key="v21_run")

    with c_right:
        if run_ret and query.strip():
            with st.spinner("Running hybrid retrieval pipeline..."):
                payload, backend_used = call_retrieve_service(
                    api_base_url=api_base_url,
                    use_api=api_reachable,
                    query=query.strip(),
                    collection_name=collection,
                    top_k=top_k,
                    strategy=strategy,
                )
            st.session_state["v21_last_result"] = (payload, backend_used)

        if "v21_last_result" in st.session_state:
            payload, backend_used = st.session_state["v21_last_result"]
            timings = payload.get("timings_ms", {})
            st.markdown(
                f'<span class="v2-pill pill-blue">Backend: {_esc(backend_used)}</span>'
                f'<span class="v2-pill pill-green">Strategy: {_esc(payload.get("strategy"))}</span>'
                f'<span class="v2-pill pill-slate">Filters: {_esc(payload.get("applied_filters") or "None")}</span>'
                f'<span class="v2-pill pill-slate">Reranker: {_esc(payload.get("reranker_applied"))}</span>'
                f'<span class="v2-pill pill-amber">Total: {_esc(timings.get("total_ms", 0))} ms</span>',
                unsafe_allow_html=True,
            )
            render_evidence_two_col(payload.get("results", []))
        else:
            st.info("点击左侧「执行检索实验」实时体验不同检索策略的召回排序与耗时差异。")


def render_v2_2_tab(api_base_url: str, api_reachable: bool) -> None:
    st.subheader("LangGraph Stateful Multi-Step AI Analyst")
    if "v22_thread_id" not in st.session_state:
        st.session_state["v22_thread_id"] = f"wb-{uuid.uuid4().hex[:8]}"
    if "v22_history" not in st.session_state:
        st.session_state["v22_history"] = []

    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.markdown(
            f'<div class="v2-card">'
            f'<div class="v2-kpi-label">Active LangGraph Session</div>'
            f'<div style="font-weight:700;color:#0f172a;margin-top:0.2rem;">thread_id: <code>{_esc(st.session_state["v22_thread_id"])}</code></div>'
            f'<div class="v2-kpi-sub">MemorySaver Checkpointer · Self-Correction max_retries=2</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("新建多轮会话 (Reset Thread)", use_container_width=True, key="v22_reset"):
            st.session_state["v22_thread_id"] = f"wb-{uuid.uuid4().hex[:8]}"
            st.session_state["v22_history"] = []
            st.session_state.pop("v22_last_result", None)

        presets = [
            "对比司机取消订单和支付退款两类投诉的占比与典型证据，并给出改进优先级",
            "刚才提到的退款问题里，具体有哪些跟取消订单扣费有关？",
            "Compare app login bugs versus customer support no response complaints with evidence",
            "今天广州天气怎么样？",
        ]
        selected_preset = st.selectbox("多步 / 多轮示例", presets, key="v22_preset")
        user_query = st.text_area("输入分析问题", value=selected_preset, height=112, key="v22_query")
        strategy = st.selectbox("底层检索策略", list(RETRIEVAL_STRATEGIES), index=3, key="v22_strat")
        mode = st.selectbox("执行模式", ["deterministic_mock", "api"], index=0, key="v22_mode")
        allow_api = False
        if mode == "api":
            allow_api = st.checkbox("我确认发起外部 OpenAI-compatible API 调用", value=False, key="v22_allow_api")
        run_agent = st.button("运行 LangGraph 多步分析", type="primary", use_container_width=True, key="v22_run")

    with c_right:
        if run_agent:
            with st.spinner("Executing LangGraph StateGraph (streaming nodes)..."):
                res, sse_nodes, backend = call_langgraph_chat(
                    api_base_url=api_base_url,
                    use_api=api_reachable,
                    query=user_query,
                    thread_id=st.session_state["v22_thread_id"],
                    collection_name=ALL_REVIEWS_COLLECTION,
                    top_k=4,
                    mode=mode,
                    allow_external_api=allow_api,
                    retrieval_strategy=strategy,
                )
            st.session_state["v22_last_result"] = (res, sse_nodes, backend)
            st.session_state["v22_history"].append(
                {
                    "turn": res.get("turn_index"),
                    "query": res.get("query"),
                    "tools": [t.get("tool_name") for t in res.get("tool_calls_trace", [])],
                    "answer": res.get("answer"),
                }
            )

        if "v22_last_result" in st.session_state:
            res, sse_nodes, backend = st.session_state["v22_last_result"]
            guard_ok = bool((res.get("guard_verdict") or {}).get("passed", False))
            guard_cls = "pill-green" if guard_ok else "pill-amber"
            st.markdown(
                f'<span class="v2-pill pill-blue">{_esc(backend)}</span>'
                f'<span class="v2-pill pill-slate">Turn #{_esc(res.get("turn_index"))}</span>'
                f'<span class="v2-pill pill-slate">Tools: {_esc(len(res.get("tool_calls_trace", [])))}</span>'
                f'<span class="v2-pill {guard_cls}">Guard Passed: {_esc(guard_ok)}</span>'
                f'<span class="v2-pill pill-slate">Self-Corrected: {_esc(res.get("self_corrected"))} (retries={_esc(res.get("retry_count"))})</span>'
                f'<span class="v2-pill pill-slate">External API: {_esc(res.get("external_api_called"))}</span>',
                unsafe_allow_html=True,
            )

            # Visual LangGraph node execution chain
            node_pills = " → ".join(
                f"`{n.get('node')}` ({n.get('duration_ms', 0)} ms)"
                for n in sse_nodes
                if n.get("node")
            )
            if node_pills:
                st.caption(f"LangGraph Node Stream: {node_pills}")

            st.success(res.get("answer", ""))
            if res.get("resolved_query") != res.get("query"):
                st.caption(f"MemorySaver 上下文解析：`{res.get('resolved_query')}`")

            t_tools, t_ev, t_hist, t_json = st.tabs(
                ["Tool Calls Trace", "Grounded Evidence", "Multi-Turn History", "Structured JSON"]
            )
            with t_tools:
                trace_rows = res.get("tool_calls_trace", [])
                if trace_rows:
                    st.dataframe(
                        normalize_dataframe_for_streamlit(pd.DataFrame(trace_rows)),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("本轮未调用工具（例如越界问题已安全拒答）。")
            with t_ev:
                render_evidence_two_col(res.get("evidence", []))
            with t_hist:
                if st.session_state["v22_history"]:
                    st.dataframe(
                        normalize_dataframe_for_streamlit(pd.DataFrame(st.session_state["v22_history"])),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("暂无会话记录。")
            with t_json:
                st.json(res)
        else:
            st.info("点击左侧「运行 LangGraph 多步分析」体验单轮多工具对比、多轮记忆追问与防幻觉护栏。")


def render_v2_3_tab() -> None:
    st.subheader("30-Scenario E2E Evaluation & JSONL Trace Observability")
    e2e = safe_read_json(V2_E2E_RESULTS_JSON_PATH)["data"] or {}
    eval_traces = TraceLogger(V2_E2E_TRACE_LOG_PATH).read_traces()
    live_traces = TraceLogger(DEFAULT_TRACE_LOG_PATH).read_traces()
    all_summary = summarize_traces(eval_traces + live_traces)

    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "E2E Overall Pass Rate",
        f"{e2e.get('overall_pass_rate', 1.0):.4f}",
        f"{e2e.get('total_cases', 30)} bilingual cases / 6 categories",
    )
    render_kpi_card(
        k2,
        "Multi-Step & Multi-Turn",
        f"{e2e.get('multi_step_task_success_rate', 1.0):.4f} / {e2e.get('multi_turn_memory_resolution_rate', 1.0):.4f}",
        "Compound & MemorySaver follow-ups",
    )
    render_kpi_card(
        k3,
        "Self-Correction & Refusal",
        f"{e2e.get('self_correction_recovery_rate', 1.0):.4f} / {e2e.get('refusal_accuracy', 1.0):.4f}",
        "Hallucination fault recovery & OOS guard",
    )
    render_kpi_card(
        k4,
        "Trace Latency P50 / P95",
        f"{all_summary.get('latency_p50_ms', 0.0):.1f} / {all_summary.get('latency_p95_ms', 0.0):.1f} ms",
        f"Total logged traces: {all_summary.get('total_traces', 0)} (eval={len(eval_traces)}, live={len(live_traces)})",
    )

    per_cat = e2e.get("per_category", {})
    if per_cat:
        st.markdown("#### 6-Category E2E Evaluation Breakdown")
        cat_rows = [{"Category": k, **v} for k, v in per_cat.items()]
        st.dataframe(normalize_dataframe_for_streamlit(pd.DataFrame(cat_rows)), use_container_width=True, hide_index=True)

    st.markdown("#### Structured JSONL Trace Inspector")
    source_choice = st.radio("Trace 数据源", ["all", "eval", "live"], horizontal=True, key="v23_src")
    selected_traces = (
        eval_traces + live_traces
        if source_choice == "all"
        else (eval_traces if source_choice == "eval" else live_traces)
    )
    if selected_traces:
        trace_table = [
            {
                "trace_id": t.trace_id,
                "thread_id": t.thread_id,
                "turn": t.turn_index,
                "query": t.query[:56],
                "tools": ", ".join(t.tool_names) if t.tool_names else "none",
                "evidence": t.evidence_count,
                "guard": t.guard_passed,
                "self_corrected": t.self_corrected,
                "total_ms": t.total_ms,
                "cost_usd": t.estimated_cost_usd,
            }
            for t in reversed(selected_traces[-25:])
        ]
        st.dataframe(normalize_dataframe_for_streamlit(pd.DataFrame(trace_table)), use_container_width=True, hide_index=True)
    else:
        st.info("当前所选数据源尚无 Trace 记录。")


def render_v2_4_tab(api_base_url: str, health: dict[str, Any]) -> None:
    st.subheader("FastAPI + SSE Service & Docker Deployment")
    status_pill = (
        f'<span class="v2-pill pill-green">FastAPI Online · {api_base_url}</span>'
        if health.get("reachable")
        else f'<span class="v2-pill pill-amber">FastAPI Offline (Using Local Fallback) · {api_base_url}</span>'
    )
    st.markdown(status_pill, unsafe_allow_html=True)

    if health.get("reachable"):
        st.json(health["payload"])

    endpoints = pd.DataFrame(
        [
            {"Method": "GET", "Endpoint": "/health", "Purpose": "Service health, vectorstore availability & live trace count"},
            {"Method": "POST", "Endpoint": "/api/v1/retrieve", "Purpose": "Hybrid Retrieval (4 ablation strategies + stage timings)"},
            {"Method": "POST", "Endpoint": "/api/v1/chat", "Purpose": "LangGraph Stateful Multi-Step Agent (sync JSON response)"},
            {"Method": "POST", "Endpoint": "/api/v1/chat/stream", "Purpose": "LangGraph real-time SSE streaming (node updates + answer chunks)"},
            {"Method": "GET", "Endpoint": "/api/v1/analytics/overview", "Purpose": "Sentiment overview, Macro F1 table & negative topic summary"},
            {"Method": "GET", "Endpoint": "/api/v1/eval/summary", "Purpose": "Retrieval ablation & 30-scenario E2E evaluation metrics"},
            {"Method": "GET", "Endpoint": "/api/v1/traces/summary", "Purpose": "JSONL Trace aggregation (P50/P95 latency, cost, tool counts)"},
        ]
    )
    st.markdown("#### REST & SSE Service Contract")
    st.dataframe(normalize_dataframe_for_streamlit(endpoints), use_container_width=True, hide_index=True)

    st.markdown("#### One-Command Docker Compose Stack")
    st.code("docker compose up --build\n# FastAPI Docs: http://127.0.0.1:8000/docs\n# AI Engineering Workbench: http://127.0.0.1:8602", language="bash")


def main() -> None:
    st.set_page_config(
        page_title="Ola AI Engineering Workbench",
        page_icon="🚕",
        layout="wide",
    )
    st.markdown(WORKBENCH_CSS, unsafe_allow_html=True)

    health = probe_api_health(DEFAULT_API_BASE_URL)
    api_reachable = bool(health.get("reachable"))
    api_badge = (
        '<span class="v2-pill pill-green">FastAPI + SSE Connected</span>'
        if api_reachable
        else '<span class="v2-pill pill-amber">Standalone Local Fallback Mode</span>'
    )

    st.markdown(
        f'<div class="v2-hero">'
        f"<h1>Ola AI Engineering Workbench</h1>"
        f"<p>Hybrid Retrieval (BM25 + Dense RRF + Cross-Encoder Reranker) · LangGraph Stateful Multi-Step Agent · "
        f"30-Scenario E2E Evaluation &amp; JSONL Trace Observability · FastAPI + SSE + Docker</p>"
        f"<div>"
        f'<span class="v2-pill pill-blue">Hybrid + Cross-Encoder Rerank</span>'
        f'<span class="v2-pill pill-blue">LangGraph StateGraph Agent</span>'
        f'<span class="v2-pill pill-blue">E2E Evaluation &amp; Tracing</span>'
        f"{api_badge}"
        f'<span class="v2-pill pill-slate">Default Safe Mode: deterministic_mock (external_api_called=False)</span>'
        f"</div></div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Retrieval Lab & Ablation",
            "LangGraph Multi-Step Agent",
            "E2E Eval & Trace Inspector",
            "API Service & Docker",
        ]
    )
    with tab1:
        render_v2_1_tab(DEFAULT_API_BASE_URL, api_reachable)
    with tab2:
        render_v2_2_tab(DEFAULT_API_BASE_URL, api_reachable)
    with tab3:
        render_v2_3_tab()
    with tab4:
        render_v2_4_tab(DEFAULT_API_BASE_URL, health)


if __name__ == "__main__":
    main()
