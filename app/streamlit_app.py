from __future__ import annotations

import ast
import json
import sys
from html import escape
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dashboard_data import (
    CURRENT_PACKAGING_STAGE,
    clean_topic_display_name,
    load_dashboard_snapshot,
    normalize_dataframe_for_streamlit,
)


CHART_HEIGHT = 340
CARD_BORDER = "#d7dee8"
CARD_SHADOW = "0 8px 24px rgba(15, 23, 42, 0.06)"
MUTED_TEXT = "#5b6678"
TEXT_COLOR = "#172033"
ACCENT = "#256d85"
SOFT_ACCENT = "#e9f5f7"
EXAMPLE_QUERIES = [
    "driver cancelled my ride",
    "refund payment issue extra charge",
    "app login not working booking issue",
    "customer support no response",
    "good smooth ride experience",
]
AI_ANALYST_EXAMPLE_QUERIES = [
    "当前项目状态是什么？",
    "展示模型表现",
    "用户主要负面主题有哪些？",
    "检索司机取消订单相关评论",
    "基于 evidence 总结司机相关投诉",
    "展示 quality guard 和 hallucination 检查结果",
    "当前项目有哪些边界和未完成内容？",
    "今天广州天气怎么样？",
]
ROUTER_COLLECTIONS = ["ola_negative_reviews", "ola_all_reviews"]
AI_ANALYST_METADATA_LABELS = {
    "get_project_overview_tool": "Project Overview",
    "get_model_performance_tool": "Model Performance",
    "get_negative_topics_tool": "Negative Topics",
    "search_reviews_tool": "Review Search",
    "generate_grounded_summary_tool": "Grounded RAG Summary",
    "get_quality_safety_tool": "Quality & Safety",
    "get_project_limitations_tool": "Project Boundaries",
    "lightweight_single_turn_ai_analyst": "Lightweight Single-turn AI Analyst",
}
AI_ANALYST_COLLECTION_LABELS = {
    "ola_negative_reviews": "Negative Reviews",
    "ola_all_reviews": "All Reviews",
}
RISK_QUERY_NOTES = [
    ("q11_good_ride_experience", "positive intent can still retrieve negative top-1 evidence; keep multiple evidence items."),
    ("q02_rude_driver_behavior", "top-5 can contain a polite-driver positive review, so ranking risk should be visible."),
    ("q07_app_not_opening", "app issue wording can overlap with generic booking/login complaints."),
    ("q18_cancellation_booking_failure", "cancellation and booking failure can span driver behavior and app workflow topics."),
]
ROADMAP_GROUPS = [
    (
        "Data & Modeling",
        ["Phase 1 ", "Phase 2 ", "Phase 3 ", "Phase 3.5 ", "Phase 3.6 "],
    ),
    (
        "Topic & Retrieval",
        ["Phase 4 ", "Phase 5 ", "Phase 5.5 "],
    ),
    (
        "RAG & Safety",
        ["Phase 6 ", "Phase 6.1 ", "Phase 6.5 ", "Phase 6.6 ", "Phase 6.7 ", "Phase 6.7.1 "],
    ),
    (
        "Dashboard",
        ["Phase 7 ", "Phase 7.1 ", "Phase 7.1.1 ", "Phase 7.2 ", "Phase 7.3 ", "Phase 7.3.1 ", "Phase 7.3.2 ", "Phase 7.3.3 "],
    ),
    (
        "Portfolio Packaging",
        ["Phase 7.4 ", "Phase 7.4.1 "],
    ),
    (
        "Tool Routing",
        ["Phase 7.5.0 ", "Phase 7.5.1 ", "Phase 7.5.1.1 ", "Phase 7.5.2 ", "Phase 7.5.3 "],
    ),
    (
        "AI Analyst Orchestration",
        ["Phase 7.6.0 ", "Phase 7.6.1 ", "Phase 7.6.2 ", "Phase 7.6.3 "],
    ),
    (
        "Release Readiness",
        [
            "Phase 7.7.0 ",
            "Phase 7.7.1 ",
            "Phase 7.7.1.1 ",
            "Phase 7.7.1.2 ",
            "Phase 7.7.1.3 ",
        ],
    ),
]


st.set_page_config(
    page_title="Ola 用户体验智能分析平台",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_dashboard_snapshot(snapshot_version: str) -> dict[str, Any]:
    del snapshot_version
    return load_dashboard_snapshot()


def load_rag_summary_runner():
    from src.rag_pipeline import run_grounded_rag_summary

    return run_grounded_rag_summary


@st.cache_resource(show_spinner=False)
def load_ai_analyst_agent():
    from src.ai_analyst_agent import run_ai_analyst_agent

    return run_ai_analyst_agent


def as_dataframe(rows: list[dict[str, Any]] | dict[str, Any] | None) -> pd.DataFrame:
    if isinstance(rows, dict):
        rows = [rows]
    return pd.DataFrame(rows or [])


def safe_display_dataframe(
    rows: list[dict[str, Any]] | dict[str, Any] | pd.DataFrame,
    *,
    columns: list[str] | None = None,
    height: int | None = None,
) -> None:
    dataframe = rows if isinstance(rows, pd.DataFrame) else as_dataframe(rows)
    if columns and not dataframe.empty:
        visible_columns = [column for column in columns if column in dataframe.columns]
        dataframe = dataframe[visible_columns]
    st.dataframe(
        normalize_dataframe_for_streamlit(dataframe),
        use_container_width=True,
        hide_index=True,
        height=height,
    )


def format_metric(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    if isinstance(value, int):
        return str(value)
    return str(value) if value not in (None, "") else "N/A"


def truncate_text(value: Any, max_chars: int = 150) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return f"{text[: max_chars - 1]}..."


def parse_structured_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value in (None, ""):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        for parser in (json.loads, ast.literal_eval):
            try:
                return parser(text)
            except (TypeError, ValueError, SyntaxError, json.JSONDecodeError):
                continue
    return value


def parse_top_results(value: Any) -> list[dict[str, Any]]:
    parsed = parse_structured_value(value)
    if parsed is None:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    results: list[dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict):
            results.append(item)
        elif item not in (None, ""):
            results.append({"review_description": str(item)})
    return results


def parse_review_payload(value: Any) -> dict[str, Any]:
    parsed = parse_structured_value(value)
    if isinstance(parsed, dict):
        return parsed
    return {"review_description": "" if parsed is None else str(parsed)}


def format_representative_review(review: Any) -> dict[str, Any]:
    payload = parse_review_payload(review)
    text = payload.get("review_description") or payload.get("text") or payload.get("review") or "N/A"
    return {
        "text": str(text or "N/A"),
        "rating": payload.get("rating", "N/A"),
        "review_date": payload.get("review_date", "N/A"),
        "country_code": payload.get("country_code", "N/A"),
        "language_code": payload.get("language_code", payload.get("laguage_code", "N/A")),
        "review_id": payload.get("review_id", "N/A"),
    }


def _strip_summary_prefix(line: str) -> tuple[str, str] | None:
    for separator in ("：", ":"):
        if separator in line:
            key, value = line.split(separator, 1)
            return key.strip(), value.strip()
    return None


def _append_section_text(current: str, addition: str) -> str:
    if not addition:
        return current
    if not current or current == "N/A":
        return addition
    return f"{current}\n{addition}"


def format_summary_sections(summary_text: Any) -> dict[str, str]:
    text = str(summary_text or "").strip()
    sections = {
        "核心结论 / Main finding": text or "N/A",
        "证据主题 / Evidence theme": "N/A",
        "代表证据 / Representative evidence": "N/A",
        "注意事项 / Caveat": "N/A",
    }
    if not text:
        return sections

    main_labels = {
        "主要抱怨点",
        "体验亮点",
        "正向反馈",
        "证据呈现正负混合",
        "本次 evidence 信号不够集中",
    }
    caveat_labels = {"谨慎建议", "注意", "局限", "限制"}
    query_line = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = _strip_summary_prefix(line)
        if not parsed:
            continue
        label, value = parsed
        if label in main_labels:
            sections["核心结论 / Main finding"] = value or line
            if "主题" in value:
                sections["证据主题 / Evidence theme"] = value
        elif label in {"代表性证据", "代表证据"}:
            sections["代表证据 / Representative evidence"] = value or line
        elif label in caveat_labels:
            sections["注意事项 / Caveat"] = _append_section_text(sections["注意事项 / Caveat"], value or line)
        elif label in {"用户问题", "Query"}:
            query_line = value or line

    if sections["证据主题 / Evidence theme"] == "N/A" and query_line:
        sections["证据主题 / Evidence theme"] = f"Query: {query_line}"
    return sections


def evidence_display_title(review: dict[str, Any] | None, fallback_rank: int | None = None, prefix: str = "Top") -> str:
    rank = None
    if isinstance(review, dict):
        rank = review.get("rank")
    if rank in (None, "", "-", "N/A"):
        rank = fallback_rank
    try:
        if isinstance(rank, float) and rank.is_integer():
            rank = int(rank)
    except AttributeError:
        pass
    return f"{prefix}-{rank}" if rank not in (None, "", "-", "N/A") else prefix


def apply_dashboard_styles() -> None:
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-size: 17px;
            color: {TEXT_COLOR};
        }}
        .block-container {{
            max-width: min(1500px, 92vw);
            margin: 0 auto;
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-size: 1.06rem;
            font-weight: 650;
            padding: 0.55rem 0.9rem;
        }}
        div[data-testid="stMetric"] {{
            border: 1px solid {CARD_BORDER};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {MUTED_TEXT};
            font-size: 0.92rem;
        }}
        div[data-testid="stMetricValue"] {{
            color: {TEXT_COLOR};
            font-weight: 750;
        }}
        .text-metric-card {{
            box-sizing: border-box;
            min-height: 105px;
            border: 1px solid {CARD_BORDER};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
        }}
        .text-metric-label {{
            color: {MUTED_TEXT};
            font-size: 0.92rem;
            line-height: 1.25;
            margin-bottom: 0.45rem;
        }}
        .text-metric-value {{
            color: {TEXT_COLOR};
            font-size: 1.35rem;
            font-weight: 750;
            line-height: 1.25;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
            overflow-wrap: break-word;
        }}
        .ai-analyst-meta-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.35rem 0 0.9rem;
        }}
        .ai-analyst-meta-card {{
            min-width: 0;
            min-height: 88px;
            border: 1px solid {CARD_BORDER};
            border-radius: 8px;
            padding: 0.8rem 0.9rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
        }}
        .ai-analyst-meta-label {{
            color: {MUTED_TEXT};
            font-size: 0.78rem;
            font-weight: 700;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }}
        .ai-analyst-meta-value {{
            color: {TEXT_COLOR};
            font-size: 1rem;
            font-weight: 750;
            line-height: 1.35;
            margin-top: 0.45rem;
            overflow-wrap: break-word;
            word-break: normal;
        }}
        .ai-analyst-meta-raw {{
            color: {MUTED_TEXT};
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.68rem;
            line-height: 1.3;
            margin-top: 0.2rem;
            overflow-wrap: normal;
            word-break: normal;
        }}
        .ai-analyst-meta-help {{
            color: {MUTED_TEXT};
            font-size: 0.74rem;
            line-height: 1.25;
            margin-top: 0.35rem;
        }}
        @media (max-width: 560px) {{
            .ai-analyst-meta-grid {{
                grid-template-columns: minmax(0, 1fr);
            }}
        }}
        @media (min-width: 561px) and (max-width: 1050px) {{
            .ai-analyst-meta-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .hero-card {{
            border: 1px solid {CARD_BORDER};
            border-radius: 18px;
            padding: 1.4rem 1.55rem;
            background: linear-gradient(135deg, #ffffff 0%, #f4fafb 100%);
            box-shadow: {CARD_SHADOW};
            margin-bottom: 1.15rem;
        }}
        .hero-title {{
            font-size: 2.1rem;
            line-height: 1.15;
            font-weight: 800;
            margin-bottom: 0.65rem;
            letter-spacing: 0;
        }}
        .hero-subtitle {{
            font-size: 1.08rem;
            color: {MUTED_TEXT};
            line-height: 1.65;
            max-width: 920px;
        }}
        .boundary-line {{
            display: inline-block;
            margin-top: 0.85rem;
            padding: 0.38rem 0.65rem;
            border-radius: 999px;
            background: {SOFT_ACCENT};
            color: #1d5f73;
            font-size: 0.93rem;
            font-weight: 650;
        }}
        .section-kicker {{
            color: {ACCENT};
            font-size: 0.82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-top: 0.35rem;
        }}
        .section-title {{
            font-size: 1.45rem;
            font-weight: 780;
            margin: 0.1rem 0 0.25rem 0;
        }}
        .section-subtitle {{
            color: {MUTED_TEXT};
            font-size: 1.02rem;
            line-height: 1.55;
            margin-bottom: 0.8rem;
        }}
        .feature-card, .insight-card, .topic-card, .evidence-card, .warning-card {{
            border: 1px solid {CARD_BORDER};
            border-radius: 14px;
            padding: 1rem 1.05rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
            margin-bottom: 0.85rem;
        }}
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.9rem;
        }}
        .summary-card {{
            border: 1px solid {CARD_BORDER};
            border-radius: 14px;
            padding: 0.95rem 1rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
            min-height: 118px;
        }}
        .summary-card-main {{
            grid-column: 1 / -1;
            background: #f7fbfc;
        }}
        .summary-label {{
            color: {ACCENT};
            font-size: 0.82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.4rem;
        }}
        .summary-body, .review-text {{
            color: {TEXT_COLOR};
            font-size: 1.02rem;
            line-height: 1.6;
            white-space: pre-wrap;
        }}
        .evidence-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.45rem 0 0.65rem 0;
        }}
        .meta-pill {{
            border: 1px solid #e4eaf1;
            border-radius: 999px;
            padding: 0.15rem 0.52rem;
            background: #f8fafc;
            color: {MUTED_TEXT};
            font-size: 0.86rem;
            font-weight: 650;
        }}
        .feature-title, .card-title {{
            font-weight: 760;
            margin-bottom: 0.35rem;
        }}
        .card-body {{
            color: {MUTED_TEXT};
            font-size: 1rem;
            line-height: 1.55;
        }}
        .roadmap-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 0.4rem 0 1rem 0;
        }}
        .roadmap-group {{
            border: 1px solid {CARD_BORDER};
            border-radius: 14px;
            padding: 1rem 1.05rem;
            background: #ffffff;
            box-shadow: {CARD_SHADOW};
        }}
        .roadmap-title {{
            font-weight: 780;
            color: {TEXT_COLOR};
            margin-bottom: 0.55rem;
        }}
        .phase-row {{
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.6rem;
            padding: 0.38rem 0;
            border-top: 1px solid #edf1f6;
        }}
        .phase-row:first-of-type {{
            border-top: 0;
        }}
        .phase-detail {{
            color: {MUTED_TEXT};
            font-size: 0.96rem;
            line-height: 1.35;
        }}
        .phase-badge {{
            display: inline-block;
            flex: 0 0 auto;
            border-radius: 999px;
            background: {SOFT_ACCENT};
            color: #1d5f73;
            font-size: 0.78rem;
            font-weight: 760;
            padding: 0.12rem 0.48rem;
            margin-top: 0.05rem;
        }}
        .current-phase {{
            background: #fff8e8;
            border-radius: 10px;
            padding-left: 0.35rem;
            padding-right: 0.35rem;
        }}
        @media (max-width: 900px) {{
            .roadmap-grid {{
                grid-template-columns: 1fr;
            }}
            .summary-grid {{
                grid-template-columns: 1fr;
            }}
        }}
        .rag-shell {{
            border: 1px solid {CARD_BORDER};
            border-radius: 16px;
            padding: 1rem;
            background: #fbfdff;
            box-shadow: {CARD_SHADOW};
            margin-bottom: 1rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def html_card(css_class: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="card-title">{escape(title)}</div>
            <div class="card-body">{escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str, kicker: str = "") -> None:
    kicker_html = f'<div class="section-kicker">{escape(kicker)}</div>' if kicker else ""
    st.markdown(
        f"""
        {kicker_html}
        <div class="section-title">{escape(title)}</div>
        <div class="section-subtitle">{escape(subtitle)}</div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(title: str, body: str) -> None:
    html_card("feature-card", title, body)


def render_insight_card(title: str, body: str) -> None:
    html_card("insight-card", title, body)


def render_generated_summary_card(summary_text: Any) -> None:
    sections = format_summary_sections(summary_text)
    lines = ['<div class="summary-grid">']
    for index, (label, body) in enumerate(sections.items()):
        class_name = "summary-card summary-card-main" if index == 0 else "summary-card"
        lines.append(
            f'<div class="{class_name}">'
            f'<div class="summary-label">{escape(label)}</div>'
            f'<div class="summary-body">{escape(body)}</div>'
            "</div>"
        )
    lines.append("</div>")
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def render_kpi_card(column, label: str, value: Any, help_text: str = "") -> None:
    column.metric(label, value, help=help_text or None)


def render_compact_metric_grid(items: list[tuple[str, Any, str]], columns_per_row: int = 4) -> None:
    for start in range(0, len(items), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, (label, value, help_text) in zip(columns, items[start : start + columns_per_row]):
            render_kpi_card(column, label, value, help_text)


def render_text_metric_card(column, label: str, value: Any, help_text: str = "") -> None:
    title_attribute = f' title="{escape(help_text)}"' if help_text else ""
    column.markdown(
        '<div class="text-metric-card"'
        f"{title_attribute}>"
        f'<div class="text-metric-label">{escape(label)}</div>'
        f'<div class="text-metric-value">{escape(str(value))}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def render_pipeline_timeline(phases: list[str], current_phase: str) -> None:
    used_indices: set[int] = set()
    lines = ['<div class="roadmap-grid">']
    for group_title, phase_prefixes in ROADMAP_GROUPS:
        group_phases: list[tuple[int, str]] = []
        for index, phase in enumerate(phases):
            if index in used_indices:
                continue
            if any(phase.startswith(prefix) for prefix in phase_prefixes):
                group_phases.append((index, phase))
                used_indices.add(index)

        lines.append('<div class="roadmap-group">')
        lines.append(f'<div class="roadmap-title">{escape(group_title)}</div>')
        for _, phase in group_phases:
            is_current = phase == current_phase
            class_name = "phase-row current-phase" if is_current else "phase-row"
            badge = '<span class="phase-badge">Current</span>' if is_current else ""
            lines.append(
                f'<div class="{class_name}">'
                f'<div class="phase-detail">{escape(phase)}</div>'
                f"{badge}"
                "</div>"
            )
        lines.append("</div>")

    remaining = [phase for index, phase in enumerate(phases) if index not in used_indices]
    if remaining:
        lines.append('<div class="roadmap-group">')
        lines.append('<div class="roadmap-title">Other</div>')
        for phase in remaining:
            lines.append(f'<div class="phase-row"><div class="phase-detail">{escape(phase)}</div></div>')
        lines.append("</div>")
    lines.append("</div>")
    st.markdown("\n".join(lines), unsafe_allow_html=True)


def render_representative_review_card(review: Any, index: int) -> None:
    payload = format_representative_review(review)
    text = payload["text"]
    rating = payload["rating"]
    review_date = payload["review_date"]
    country_code = payload["country_code"]
    language_code = payload["language_code"]
    review_id = payload["review_id"]

    st.markdown(
        f"""
        <div class="evidence-card">
            <div class="card-title">Representative Review {index}</div>
            <div class="card-body">
                rating: {escape(str(rating))} | date: {escape(str(review_date))} |
                country: {escape(str(country_code))} | language: {escape(str(language_code))}
            </div>
            <div style="margin-top:0.55rem;">{escape(truncate_text(text, 260))}</div>
            <div class="card-body" style="margin-top:0.55rem;">review_id: {escape(str(review_id))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if str(text) != truncate_text(text, 260):
        st.caption(f"Full text for Representative Review {index}")
        st.code(str(text), language="text")


def render_topic_cards(topics: list[dict[str, Any]]) -> None:
    for topic in topics:
        share = format_metric(topic.get("topic_share"), 3)
        display_name = str(topic.get("topic_display_name") or topic.get("topic_name", ""))
        original_name = str(topic.get("topic_original_name") or topic.get("topic_name", ""))
        st.markdown(
            f"""
            <div class="topic-card">
                <div class="card-title">{escape(display_name)}</div>
                <div class="card-body">
                    Size: {escape(str(topic.get("topic_size", "")))} reviews | Share: {escape(share)}<br>
                    Keywords: {escape(str(topic.get("top_keywords", "")))}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Representative reviews for {display_name}", expanded=False):
            if original_name != display_name:
                st.caption(f"Original clustering topic_name: {original_name}")
            for index, review in enumerate(topic.get("representative_reviews", []), start=1):
                render_representative_review_card(review, index)


def render_top_results_expanders(cases: list[dict[str, Any]] | None, title: str) -> None:
    if not cases:
        st.caption(f"{title}: no top-k evidence payload available.")
        return

    with st.expander(title, expanded=False):
        for case_index, case in enumerate(cases, start=1):
            if not isinstance(case, dict):
                st.caption(f"Case {case_index}: unsupported case payload.")
                continue

            query_id = case.get("query_id", f"case_{case_index}")
            query = case.get("query", "")
            st.markdown(f"**{query_id}** {escape(str(query))}")
            top_results = parse_top_results(case.get("top_results"))
            if not top_results:
                st.caption("No top_results available for this case.")
                continue

            rows: list[dict[str, Any]] = []
            for fallback_rank, result in enumerate(top_results, start=1):
                rows.append(
                    {
                        "rank": result.get("rank", fallback_rank),
                        "review_id": result.get("review_id", "N/A"),
                        "rating": result.get("rating", "N/A"),
                        "sentiment": result.get("sentiment_label", result.get("sentiment", "N/A")),
                        "topic": result.get("topic_name", result.get("topic_id", "N/A")),
                        "similarity": result.get("similarity", "N/A"),
                        "review": truncate_text(result.get("review_description", result.get("text", "N/A")), 180),
                    }
                )
            safe_display_dataframe(rows, height=220)


def render_evidence_card(review: dict[str, Any], title: str | None = None, fallback_rank: int | None = None) -> None:
    label = title or evidence_display_title(review, fallback_rank)
    sentiment = review.get("sentiment_label", review.get("sentiment", "N/A")) or "N/A"
    topic_id = review.get("topic_id")
    topic_name = review.get("topic_name") or review.get("topic")
    topic = (
        clean_topic_display_name(topic_id, topic_name)
        if topic_name not in (None, "") or topic_id not in (None, "")
        else "N/A"
    )
    review_id = review.get("review_id") or "N/A"
    review_text = review.get("review_description") or review.get("text") or "N/A"
    similarity = format_metric(review.get("similarity"), 3)
    rating = review.get("rating", "N/A")
    st.markdown(
        f"""
        <div class="evidence-card">
            <div class="card-title">{escape(label)}</div>
            <div class="evidence-meta">
                <span class="meta-pill">rating {escape(str(rating))}</span>
                <span class="meta-pill">{escape(str(sentiment))}</span>
                <span class="meta-pill">similarity {escape(str(similarity))}</span>
                <span class="meta-pill">{escape(str(topic))}</span>
            </div>
            <div class="review-text">{escape(truncate_text(review_text, 360))}</div>
            <div class="card-body" style="margin-top:0.55rem;">
                review_id: {escape(str(review_id))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence_grid(
    evidence: list[Any],
    item_renderer: Callable[[Any, int], None],
) -> None:
    paired_count = len(evidence) - (len(evidence) % 2)
    for start in range(0, paired_count, 2):
        columns = st.columns(2)
        for offset, column in enumerate(columns):
            index = start + offset + 1
            with column:
                item_renderer(evidence[start + offset], index)

    if paired_count < len(evidence):
        item_renderer(evidence[-1], len(evidence))


def render_review_evidence_grid(
    evidence: list[Any],
    *,
    title_prefix: str | None = None,
) -> None:
    def display_item(item: Any, index: int) -> None:
        if not isinstance(item, dict):
            st.json(item)
            return
        title = f"{title_prefix} {index}" if title_prefix else None
        render_evidence_card(item, title=title, fallback_rank=index)

    render_evidence_grid(evidence, display_item)


def show_warnings(warnings: list[str] | None) -> None:
    for warning in warnings or []:
        st.warning(warning)


def rag_demo_error_hints(error: Exception) -> list[str]:
    message = str(error)
    lowered = message.lower()
    hints: list[str] = []
    if "collection" in lowered or "not found" in lowered or "does not exist" in lowered:
        hints.append("可能缺少指定的 Chroma collection，请确认 collection 名称和本地 vectorstore 状态。")
    if "chroma" in lowered or "vectorstore" in lowered or "persist" in lowered:
        hints.append("可能缺少或无法读取 vectorstore/chroma，请确认 Phase 5 输出仍在本地。")
    if "api key" in lowered or "authentication" in lowered or "unauthorized" in lowered:
        hints.append("外部 API 配置可能缺失或无效；mock mode 不需要外部 API。")
    if "connection" in lowered or "timeout" in lowered:
        hints.append("外部 API 或本地服务连接失败；可以先切回 mock mode 做展示。")
    return hints or ["请检查 Chroma vectorstore、依赖、模型缓存或 API 配置。"]


def render_header(snapshot: dict[str, Any]) -> None:
    apply_dashboard_styles()
    project = snapshot["project"]
    st.caption(
        "Local Streamlit demo | Evidence-first UX analytics | "
        f"Packaging stage: {project['current_packaging_stage']} | "
        f"Capability checkpoint: {project['capability_checkpoint']}"
    )
    if snapshot.get("warnings"):
        with st.expander("数据读取 warning", expanded=True):
            show_warnings(snapshot["warnings"])


def render_project_overview(snapshot: dict[str, Any]) -> None:
    sentiment = snapshot["sentiment"]
    counts = sentiment["sentiment_counts"]
    project = snapshot["project"]
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Ola 用户体验智能分析平台</div>
            <div class="hero-subtitle">
                从 3578 条用户评论中自动识别情绪、聚类投诉主题，并基于真实评论证据生成 grounded summary。
                这个页面用于展示从数据清洗到检索增强总结的完整 AI 应用链路。
            </div>
            <div class="boundary-line">
                本地 Streamlit demo；已有 deterministic rule-based Tool Router 和 lightweight single-turn AI Analyst Orchestrator，
                但不是完整 Agent、生产系统或云部署系统。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_header(
        "核心能力",
        "每个模块都保留真实数据、真实指标和阶段边界，避免把未完成能力包装成已完成产品。",
        "Product Capabilities",
    )
    feature_cards = [
        ("Sentiment Classification", "对 3578 条评论进行 negative / neutral / positive 三分类，并解释 neutral 瓶颈。"),
        ("Negative Topic Clustering", "对 1888 条负面评论做 KMeans 主题聚类，用于发现投诉方向。"),
        ("Chroma Retrieval", "用 MiniLM embedding 和 Chroma collection 检索真实评论证据。"),
        ("Grounded RAG Summary", "基于 retrieved reviews 生成受证据约束的 mock / API summary。"),
        ("Rule-based Tool Router", "用 deterministic 规则识别 8 类 intent，并选择一个本地工具。"),
        ("Single-turn Orchestrator", "把 Router 结果整理为可审查的 answer、evidence、metrics 和 limitations。"),
    ]
    for start in range(0, len(feature_cards), 3):
        feature_columns = st.columns(3)
        for column, (title, body) in zip(feature_columns, feature_cards[start : start + 3]):
            with column:
                render_feature_card(title, body)

    render_compact_metric_grid(
        [
            ("Total Reviews", sentiment["total_reviews"], "清洗后的评论总数"),
            ("Negative", counts.get("negative", 0), "rating 1-2"),
            ("Neutral", counts.get("neutral", 0), "rating 3，主要瓶颈"),
            ("Positive", counts.get("positive", 0), "rating 4-5"),
        ]
    )

    render_section_header(
        "情感分布洞察",
        "负面与正面评论都占较大比例，neutral 样本少且语义模糊，因此后续模型评估优先看 Macro F1。",
        "Data Snapshot",
    )
    insight_col, chart_col = st.columns([1, 1.15])
    with insight_col:
        render_insight_card(
            "为什么 neutral 是瓶颈",
            sentiment["neutral_bottleneck_note"],
        )
        render_insight_card(
            "能力 checkpoint",
            f"{project['capability_checkpoint']}。这是当前模型、Router 和 Orchestrator 的真实能力基线。",
        )
        render_insight_card(
            "当前发布治理阶段",
            f"{project['current_packaging_stage']}。本阶段只做最后三项 display consistency 修复与 freeze approval 准备，"
            "不新增模型、算法、RAG、Tool Router 或 Agent 能力；最终视觉批准仍等待用户真实浏览器复核。",
        )
    distribution = as_dataframe(sentiment["sentiment_distribution"])
    with chart_col:
        if not distribution.empty:
            fig = px.bar(
                distribution,
                x="sentiment",
                y="count",
                color="sentiment",
                text="count",
                color_discrete_map={"negative": "#b85450", "neutral": "#8a94a6", "positive": "#2a9d8f"},
            )
            fig.update_layout(showlegend=False, yaxis_title="Reviews", xaxis_title="", height=330, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)

    render_section_header("阶段路线图", "从数据清洗到发布前真实性治理的当前完成范围。", "Roadmap")
    render_pipeline_timeline(project["completed_phases"], project["current_packaging_stage"])
    html_card(
        "warning-card",
        "项目边界",
        "当前已有 deterministic rule-based Tool Router 与 lightweight single-turn AI Analyst Orchestrator；"
        "不是完整 Agent，没有多轮 memory、planner 或 autonomous loop；没有使用 LangChain / LangGraph；"
        "当前是本地 Streamlit demo，不是生产系统或云部署系统，也不是完整人工 hallucination benchmark。",
    )


def render_model_performance(snapshot: dict[str, Any]) -> None:
    model_payload = snapshot["model_performance"]
    rows = model_payload["rows"]
    model_df = as_dataframe(rows)
    render_section_header(
        "模型表现",
        "模型选择以 Macro F1 为主，不只看 Accuracy；neutral 类少且标签含义模糊，是三分类主要瓶颈。",
        "Model Performance",
    )
    performance_lookup = {row["model"]: row["macro_f1"] for row in rows}
    render_compact_metric_grid(
        [
            ("Best 3-class model", "DistilBERT", "true fine-tuning with a custom PyTorch training loop"),
            ("Macro F1", format_metric(performance_lookup.get("DistilBERT true fine-tuning")), "三分类最佳"),
            ("MiniLM + LR", format_metric(performance_lookup.get("MiniLM embedding + Logistic Regression")), "embedding classification"),
            ("Binary control", format_metric(performance_lookup.get("Negative vs Positive TF-IDF + Logistic Regression")), "neutral removed"),
        ]
    )
    render_insight_card(
        "核心结论",
        "DistilBERT true fine-tuning 在三分类中 Macro F1 最好；MiniLM 是 embedding classification，不是 BERT fine-tuning。"
        "二分类得分高是因为移除了 neutral，不能替代三分类结论。",
    )
    if not model_df.empty:
        chart_df = model_df.copy()
        chart_df["short_model"] = ["TF-IDF RF", "MiniLM + LR", "DistilBERT", "Binary TF-IDF LR"]
        fig = px.bar(
            chart_df,
            x="short_model",
            y="macro_f1",
            color="phase",
            text="macro_f1",
            color_discrete_sequence=["#355c7d", "#2a9d8f", "#6c5b7b", "#d6a84f"],
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig.update_layout(xaxis_title="", yaxis_title="Macro F1", yaxis_range=[0, 1], height=330, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    st.warning(model_payload["neutral_bottleneck_note"])
    with st.expander("查看完整模型表现表", expanded=False):
        safe_display_dataframe(model_df, height=220)


def render_negative_topics(snapshot: dict[str, Any]) -> None:
    topics_payload = snapshot["topics"]
    render_section_header(
        "负面主题聚类",
        "主题聚类用于快速发现负面评论中的主要投诉方向；它是探索性分析，不是人工标注 taxonomy。",
        "Negative Topics",
    )
    render_compact_metric_grid(
        [
            ("Negative Reviews", topics_payload["negative_review_count"], "用于聚类的负面评论"),
            ("KMeans k", topics_payload["kmeans_k"], "最终主题数量"),
        ],
        columns_per_row=2,
    )
    topics_df = as_dataframe(
        [
            {
                "topic_id": item["topic_id"],
                "topic_name": item["topic_name"],
                "topic_display_name": item.get("topic_display_name", item["topic_name"]),
                "topic_size": item["topic_size"],
                "topic_share": item["topic_share"],
                "top_keywords": item["top_keywords"],
            }
            for item in topics_payload["topics"]
        ]
    )
    if not topics_df.empty:
        fig = px.bar(
            topics_df,
            x="topic_size",
            y="topic_display_name",
            orientation="h",
            color="topic_size",
            text="topic_size",
            color_continuous_scale="Teal",
        )
        fig.update_layout(showlegend=False, coloraxis_showscale=False, xaxis_title="Negative Reviews", yaxis_title="", height=340, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
    html_card(
        "warning-card",
        "Topic 命名边界",
        "如果 topic 名称包含多语言或噪声 token，当前 UI 只使用更可读的 display name；原始 topic_name 保留在 expander 中，不会改写聚类结果。",
    )
    render_topic_cards(topics_payload["topics"])
    with st.expander("查看 topic_summary 表", expanded=False):
        safe_display_dataframe(topics_df, height=260)


def render_retrieval_evaluation(snapshot: dict[str, Any]) -> None:
    retrieval = snapshot["retrieval"]
    metrics_by_collection = retrieval["metrics_by_collection"]
    all_metrics = metrics_by_collection.get("ola_all_reviews", {})
    negative_metrics = metrics_by_collection.get("ola_negative_reviews", {})
    all_scope = all_metrics.get("all_queries", {})
    negative_suitable = negative_metrics.get("suitable_queries", {})
    negative_complaint = negative_metrics.get("complaint_only", negative_metrics.get("complaint_only_queries", negative_suitable))

    render_section_header(
        "检索评估",
        "检索评估使用固定 query set 和弱监督规则，衡量 Chroma retrieval 是否能返回相关真实评论。",
        "Retrieval Evaluation",
    )
    render_compact_metric_grid(
        [
            ("All reviews P@3", format_metric(all_scope.get("precision_at_3")), "ola_all_reviews"),
            ("All reviews Hit@5", format_metric(all_scope.get("hit_at_5")), "ola_all_reviews"),
            ("Negative suitable P@3", format_metric(negative_suitable.get("precision_at_3")), "ola_negative_reviews"),
            ("Complaint-only MRR", format_metric(negative_complaint.get("mrr")), "negative query subset"),
        ]
    )
    html_card(
        "warning-card",
        "检索评估边界",
        "这是基于 expected sentiment / keywords / topic metadata 的弱监督 retrieval evaluation，不是人工标注 gold benchmark。"
        "当 top-1 不稳定时，RAG summary 必须保留多条 evidence。",
    )
    success_columns = ["query_id", "query", "collection_name", "precision_at_3", "precision_at_5", "hit_at_5", "mrr", "expected_sentiment"]
    st.subheader("Success Cases")
    safe_display_dataframe(retrieval["success_case_display_rows"], columns=success_columns, height=240)
    render_top_results_expanders(retrieval["success_cases"][:4], "查看 success cases 的 Top-k evidence 摘要")

    st.subheader("Ranking Risk Cases")
    risk_cols = st.columns(2)
    for index, (query_id, note) in enumerate(RISK_QUERY_NOTES):
        with risk_cols[index % 2]:
            html_card("warning-card", query_id, note)
    with st.expander("查看完整 retrieval metrics 表", expanded=False):
        rows: list[dict[str, Any]] = []
        for collection_name, scope_payload in metrics_by_collection.items():
            for scope_name, metrics in scope_payload.items():
                row = {"collection": collection_name, "scope": scope_name}
                row.update(metrics)
                rows.append(row)
        safe_display_dataframe(rows, height=260)


def render_list(title: str, items: list[Any]) -> None:
    st.markdown(f"**{title}**")
    if not items:
        st.caption("无")
    for item in items:
        st.write(f"- {item}")


def render_rag_evidence_inspector(result: dict[str, Any]) -> None:
    retrieved_reviews = result.get("retrieved_reviews", [])
    if not isinstance(retrieved_reviews, list):
        retrieved_reviews = []
    summary = result.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    evidence_used = summary.get("evidence_used", [])
    if not isinstance(evidence_used, list):
        evidence_used = []

    st.markdown("### Evidence Inspector")
    retrieved_tab, used_tab = st.tabs(["Retrieved Evidence", "Evidence Used"])
    with retrieved_tab:
        if not retrieved_reviews:
            st.warning("没有检索到评论证据。")
        else:
            render_review_evidence_grid(retrieved_reviews)
        with st.expander("查看 retrieved evidence 表格", expanded=False):
            safe_display_dataframe(retrieved_reviews, height=260)

    with used_tab:
        if not evidence_used:
            st.caption("本次 summary 没有使用 evidence。")
        else:
            render_review_evidence_grid(evidence_used, title_prefix="Evidence")


def render_rag_summary_demo() -> None:
    render_section_header(
        "RAG Summary Demo",
        "输入业务问题后，系统先检索真实评论 evidence，再用 mock 或显式授权的 API mode 生成 grounded summary。",
        "Interactive Workbench",
    )
    st.info("默认使用 mock mode；选择 api 后仍必须二次确认才会调用本地配置的外部服务。页面加载时不会调用 Chroma 或外部 API。")
    left, right = st.columns([0.86, 1.35])
    result: dict[str, Any] | None = None
    with left:
        selected_example = st.selectbox("示例 query", EXAMPLE_QUERIES, index=0)
        query = st.text_area("业务问题 / Query", value=selected_example, height=94)
        collection_name = st.selectbox("Collection", ["ola_all_reviews", "ola_negative_reviews"])
        top_k = st.slider("Top K", min_value=1, max_value=10, value=5)
        generation_mode = st.radio("Generation mode", ["mock", "api"], horizontal=True, index=0)
        allow_external_api = False
        if generation_mode == "api":
            allow_external_api = st.checkbox(
                "我确认允许本次调用本地配置的外部 LLM API",
                value=False,
            )
        run_clicked = st.button("Run grounded summary", type="primary", use_container_width=True)

    if run_clicked:
        if not query.strip():
            st.warning("请输入 query。")
            return
        active_mode = generation_mode
        if generation_mode == "api" and not allow_external_api:
            st.warning("API mode 未二次确认：本次自动使用 mock mode，不调用外部 API。")
            active_mode = "mock"
        try:
            with st.spinner("正在检索真实评论并生成 grounded summary..."):
                run_grounded_rag_summary = load_rag_summary_runner()
                result = run_grounded_rag_summary(
                    query=query,
                    collection_name=collection_name,
                    top_k=top_k,
                    generation_mode=active_mode,
                )
        except Exception as exc:
            st.error("RAG Summary Demo 执行失败。")
            for hint in rag_demo_error_hints(exc):
                st.warning(hint)
            with st.expander("错误详情", expanded=False):
                st.code(str(exc))
            return

    with right:
        if result is None:
            html_card(
                "insight-card",
                "等待运行",
                "选择 query 和 collection 后点击 Run。结果会在这里展示 Generated Summary、Limitations、Warnings 和 Grounding Checks。",
            )
        else:
            summary = result.get("summary", {})
            grounding_checks = summary.get("grounding_checks", {})
            st.markdown("### 生成总结 / Generated Summary")
            render_generated_summary_card(summary.get("generated_summary", ""))
            cols = st.columns(2)
            with cols[0]:
                render_list("Limitations", summary.get("limitations", []))
            with cols[1]:
                render_list("Warnings", summary.get("warnings", []))
            render_compact_metric_grid(
                [
                    ("external_api_called", str(summary.get("external_api_called", False)), ""),
                    ("fallback_to_mock", str(grounding_checks.get("fallback_to_mock", False)), ""),
                    ("parse_error", str(grounding_checks.get("parse_error", False)), ""),
                    ("invalid_evidence_ids", len(grounding_checks.get("invalid_evidence_ids", [])), ""),
                ]
            )
            with st.expander("查看 grounding_checks JSON", expanded=False):
                st.json(grounding_checks)

    if result is not None:
        render_rag_evidence_inspector(result)


def ai_analyst_metadata_display(field: str, value: Any) -> tuple[str, str | None]:
    raw_value = "N/A" if value is None or value == "" else str(value)
    if field in {"selected_tool", "agent_type"} and raw_value in AI_ANALYST_METADATA_LABELS:
        return AI_ANALYST_METADATA_LABELS[raw_value], raw_value
    return raw_value, None


def _breakable_identifier_html(value: str) -> str:
    return escape(value).replace("_", "_<wbr>")


def render_ai_analyst_metadata(result: dict[str, Any]) -> None:
    items = [
        ("intent", result.get("intent", "unknown"), "Router intent"),
        ("selected_tool", result.get("selected_tool") or "N/A", "local tool"),
        ("agent_type", result.get("agent_type", "N/A"), "single-turn composition"),
        ("is_full_agent", str(result.get("is_full_agent", False)), "must stay False"),
        ("external_api_called", str(result.get("external_api_called", False)), "must stay False"),
        ("status", result.get("status", "unknown"), "Orchestrator result"),
    ]
    cards = ['<div class="ai-analyst-meta-grid">']
    for label, value, help_text in items:
        display_value, raw_identifier = ai_analyst_metadata_display(label, value)
        raw_html = (
            f'<div class="ai-analyst-meta-raw">{_breakable_identifier_html(raw_identifier)}</div>'
            if raw_identifier
            else ""
        )
        cards.append(
            '<div class="ai-analyst-meta-card">'
            f'<div class="ai-analyst-meta-label">{escape(label)}</div>'
            f'<div class="ai-analyst-meta-value">{escape(display_value)}</div>'
            f"{raw_html}"
            f'<div class="ai-analyst-meta-help">{escape(help_text)}</div>'
            "</div>"
        )
    cards.append("</div>")
    st.markdown("".join(cards), unsafe_allow_html=True)


def normalize_ai_analyst_answer_display(result: dict[str, Any]) -> str:
    raw_answer = str(result.get("answer") or "当前没有返回可展示的分析回答。")
    topic_items: list[Any] = []

    evidence = result.get("evidence", [])
    if isinstance(evidence, list):
        topic_items.extend(evidence)

    metrics = result.get("metrics", {})
    if isinstance(metrics, dict):
        top_topics = metrics.get("top_topics", [])
        if isinstance(top_topics, list):
            topic_items.extend(top_topics)

    display_answer = raw_answer
    for item in topic_items:
        if not isinstance(item, dict):
            continue
        raw_topic_name = item.get("topic_name") or item.get("topic")
        if raw_topic_name in (None, ""):
            continue
        raw_topic_text = str(raw_topic_name).strip()
        display_topic_name = clean_topic_display_name(item.get("topic_id"), raw_topic_text)
        if display_topic_name != raw_topic_text:
            display_answer = display_answer.replace(raw_topic_text, display_topic_name)

    return display_answer


def render_ai_analyst_answer(result: dict[str, Any]) -> None:
    st.markdown("### AI Analyst Answer")
    answer = normalize_ai_analyst_answer_display(result)
    status = str(result.get("status") or "unknown").lower()
    if status == "error":
        st.error(answer)
    elif status == "warning":
        st.warning(answer)
    else:
        st.success(answer)


def render_ai_analyst_evidence_item(item: Any, index: int) -> None:
    if isinstance(item, dict):
        review_fields = {
            "review_id",
            "review_description",
            "text",
            "rating",
            "sentiment",
            "sentiment_label",
            "topic",
            "topic_name",
            "similarity",
        }
        if review_fields.intersection(item):
            render_evidence_card(item, title=f"Evidence {index}", fallback_rank=index)
        else:
            st.json(item)
    elif isinstance(item, str):
        st.code(item, language="text")
    else:
        st.json(item)


def render_ai_analyst_evidence(evidence: Any) -> None:
    st.markdown("### Evidence")
    if not isinstance(evidence, list) or not evidence:
        st.info("本次没有返回 evidence，不能据此形成具体评论结论。")
        return

    render_evidence_grid(evidence, render_ai_analyst_evidence_item)


def _metric_card_value(value: Any) -> Any:
    if isinstance(value, (list, tuple, set, dict)):
        return len(value)
    return value


def ai_analyst_collection_display_name(collection_name: Any) -> Any:
    if isinstance(collection_name, str):
        return AI_ANALYST_COLLECTION_LABELS.get(collection_name, collection_name)
    return collection_name


def render_ai_analyst_metric_grid(
    items: list[tuple[str, Any, str]],
    columns_per_row: int = 4,
) -> None:
    for start in range(0, len(items), columns_per_row):
        columns = st.columns(columns_per_row)
        for column, (label, value, help_text) in zip(
            columns,
            items[start : start + columns_per_row],
        ):
            if label == "Collection":
                render_text_metric_card(column, label, value, help_text)
            else:
                render_kpi_card(column, label, value, help_text)


def build_ai_analyst_metric_items(result: dict[str, Any]) -> list[tuple[str, Any, str]]:
    metrics = result.get("metrics", {})
    if not isinstance(metrics, dict) or not metrics:
        return []

    grounding_checks = metrics.get("grounding_checks", {})
    if not isinstance(grounding_checks, dict):
        grounding_checks = {}

    items: list[tuple[str, Any, str]] = []

    def add_item(label: str, value: Any, help_text: str) -> None:
        if value is not None:
            items.append((label, _metric_card_value(value), help_text))

    add_item(
        "Collection",
        ai_analyst_collection_display_name(metrics.get("collection_name")),
        "raw identifier in full Metrics JSON",
    )
    add_item("Top K", metrics.get("top_k"), "requested retrieval depth")
    if isinstance(result.get("evidence"), list):
        add_item("Evidence", len(result["evidence"]), "returned evidence items")
    add_item("Evidence Used", grounding_checks.get("evidence_used_count"), "summary citations")
    add_item(
        "Unsupported Claims",
        grounding_checks.get("unsupported_claims_detected"),
        "quality guard result",
    )
    add_item("API Called", grounding_checks.get("api_called"), "must remain False here")
    add_item("Fallback", grounding_checks.get("fallback_to_mock"), "mock fallback state")
    add_item("Parse Error", grounding_checks.get("parse_error"), "response parsing")
    add_item(
        "Invalid Evidence IDs",
        grounding_checks.get("invalid_evidence_ids"),
        "citation validation",
    )
    add_item("Generation Mode", metrics.get("generation_mode"), "current summary mode")
    return items


def render_ai_analyst_metrics(result: dict[str, Any]) -> None:
    metrics = result.get("metrics", {})
    if not isinstance(metrics, dict) or not metrics:
        st.caption("本次没有返回 metrics。")
        return

    metric_items = build_ai_analyst_metric_items(result)
    if metric_items:
        st.markdown("#### Key Metrics")
        render_ai_analyst_metric_grid(metric_items, columns_per_row=4)
    else:
        st.caption("本次 metrics 没有适合摘要展示的字段，请查看完整 JSON。")

    with st.expander("查看完整 Metrics JSON", expanded=False):
        st.json(metrics)


def render_ai_analyst_summary(result: dict[str, Any]) -> None:
    render_ai_analyst_metadata(result)

    if result.get("is_full_agent") is not False:
        st.error("安全边界异常：is_full_agent 必须保持 False。")
    if result.get("external_api_called") is not False:
        st.error("安全边界异常：external_api_called 必须保持 False。")

    render_ai_analyst_answer(result)


def render_ai_analyst_detail_tabs(result: dict[str, Any]) -> None:
    evidence_tab, metrics_tab, warnings_tab, trace_tab, raw_tab = st.tabs(
        ["Evidence", "Metrics", "Warnings & Limitations", "Source Trace", "Raw Output"]
    )

    with evidence_tab:
        render_ai_analyst_evidence(result.get("evidence", []))

    with metrics_tab:
        render_ai_analyst_metrics(result)

    with warnings_tab:
        warnings = result.get("warnings", [])
        limitations = result.get("limitations", [])
        warnings_column, limitations_column = st.columns(2)
        with warnings_column:
            st.markdown("#### Warnings")
            if warnings:
                show_warnings(warnings)
            else:
                st.caption("无 warnings。")
        with limitations_column:
            st.markdown("#### Limitations")
            if limitations:
                for limitation in limitations:
                    st.info(str(limitation))
            else:
                st.caption("无 additional limitations。")

    with trace_tab:
        source_trace = result.get("source_trace", {})
        if source_trace:
            st.json(source_trace)
        else:
            st.caption("本次没有返回 source_trace。")

    with raw_tab:
        st.caption("完整 Orchestrator schema，仅用于调试与审查；默认不占用主视觉空间。")
        st.json(result)


def render_ai_analyst_result(result: dict[str, Any]) -> None:
    render_ai_analyst_summary(result)
    render_ai_analyst_detail_tabs(result)


def render_ai_analyst_demo() -> None:
    render_section_header(
        "AI Analyst / 单轮分析助手 Demo",
        "lightweight single-turn AI Analyst Orchestrator：上方聚焦输入、状态与主回答，下方 tabs 保留完整审查信息。",
        "Phase 7.7.1.3 Freeze Approval Prep",
    )
    st.info(
        "这是 lightweight single-turn AI Analyst Orchestrator，不是完整 Agent。"
        "它没有多轮记忆、planner 或 autonomous loop，没有使用 LangChain / LangGraph，也不会调用外部 API。"
        "RAG summary 默认仍使用 mock mode，external_api_called 应保持 False。"
    )

    left, right = st.columns([1, 2])
    result: dict[str, Any] | None = None

    with left:
        selected_example = st.selectbox("示例问题", AI_ANALYST_EXAMPLE_QUERIES, index=4)
        query = st.text_area("用户问题 / Query", value=selected_example, height=110)
        collection_name = st.selectbox("检索集合 Collection", ROUTER_COLLECTIONS, index=0)
        top_k = st.slider("top_k / top_n", min_value=1, max_value=10, value=5)
        analyze_clicked = st.button("开始分析", type="primary", use_container_width=True)
        st.caption("只有点击“开始分析”后，才会运行单轮分析助手。页面加载时不会运行 Orchestrator、Chroma 或 RAG。")

    if analyze_clicked:
        if not query.strip():
            st.warning("请输入用户问题。")
        else:
            try:
                with st.spinner("正在通过本地 AI Analyst Orchestrator 分析问题..."):
                    agent = load_ai_analyst_agent()
                    result = agent(
                        query.strip(),
                        collection_name=collection_name,
                        top_k=top_k,
                    )
            except Exception:
                st.error("AI Analyst Orchestrator 执行失败，未生成替代数据，也没有调用外部 API。")
                result = None

    with right:
        if result is None:
            html_card(
                "insight-card",
                "等待输入问题",
                "请选择示例问题或手动输入 query，必要时调整 collection 和 top_k，然后点击“开始分析”查看结构化回答。",
            )
            return

        if not isinstance(result, dict):
            st.error("AI Analyst Orchestrator 返回了无法展示的结果格式。")
        else:
            render_ai_analyst_summary(result)

    if isinstance(result, dict):
        st.markdown("#### 详细结果 / Detail Inspector")
        render_ai_analyst_detail_tabs(result)


def readable_metric_label(key: str) -> str:
    mapping = {
        "citation_validity_rate": "Citation Validity",
        "schema_consistency_rate": "Schema Consistency",
        "unsupported_claim_rate": "Unsupported Claim Rate",
        "invalid_evidence_id_count": "Invalid Evidence IDs",
        "parse_error_case_count": "Parse Errors",
        "fallback_case_count": "Fallback Count",
        "mixed_evidence_warning_coverage": "Mixed Evidence Warning Coverage",
    }
    return mapping.get(key, key)


def render_quality_and_safety(snapshot: dict[str, Any]) -> None:
    quality = snapshot["summary_quality"]
    real_api = snapshot["real_api_validation"]
    render_section_header(
        "质量与安全护栏",
        "Quality guard 是轻量工程检查，不是完整 hallucination benchmark；Real API validation 是 3-query smoke validation，不是开放域 RAG benchmark。",
        "Quality & Safety",
    )
    metrics = quality["metrics"]
    st.subheader("Summary Quality Guard")
    metric_items = [
        "citation_validity_rate",
        "schema_consistency_rate",
        "unsupported_claim_rate",
        "invalid_evidence_id_count",
        "parse_error_case_count",
        "fallback_case_count",
        "mixed_evidence_warning_coverage",
    ]
    render_compact_metric_grid(
        [(readable_metric_label(key), format_metric(metrics.get(key)), "") for key in metric_items]
    )

    st.subheader("Real API Validation")
    real_metrics = real_api["quality_guard_summary"].copy()
    render_compact_metric_grid(
        [
            ("Provider", real_api["provider"], "OpenAI-compatible"),
            ("Model", real_api["model"], "configured local provider"),
            ("Queries", real_api["num_queries"], "3-query smoke validation"),
            ("External API Called", str(real_api["external_api_called"]), "historical validation output"),
            ("Parse Errors", real_metrics.get("parse_error_case_count", 0), ""),
            ("Fallback Count", real_metrics.get("fallback_case_count", 0), ""),
            ("Invalid Evidence IDs", real_metrics.get("invalid_evidence_id_count", 0), ""),
        ]
    )
    html_card(
        "warning-card",
        "评估边界",
        "Phase 6.6 是 lightweight engineering guard；Phase 6.7 是 3-query real API smoke validation。二者都不是完整人工评测或开放域 RAG benchmark。",
    )
    with st.expander("查看完整 quality / real API metrics", expanded=False):
        real_metrics.update(
            {
                "provider": real_api["provider"],
                "model": real_api["model"],
                "num_queries": real_api["num_queries"],
                "external_api_called": real_api["external_api_called"],
                "revision": real_api["revision"],
            }
        )
        safe_display_dataframe(real_metrics)
    with st.expander("Real API example summaries", expanded=False):
        for example in real_api["examples"]:
            st.markdown(f"**{example.get('query', '')}**")
            st.write(example.get("generated_summary", ""))
            render_list("Warnings", example.get("warnings", []))
            render_list("Limitations", example.get("limitations", []))


def main() -> None:
    snapshot = get_dashboard_snapshot(CURRENT_PACKAGING_STAGE)
    render_header(snapshot)
    tabs = st.tabs(
        [
            "Project Overview",
            "Model Performance",
            "Negative Topics",
            "Retrieval Evaluation",
            "RAG Summary Demo",
            "AI Analyst",
            "Quality & Safety",
        ]
    )
    with tabs[0]:
        render_project_overview(snapshot)
    with tabs[1]:
        render_model_performance(snapshot)
    with tabs[2]:
        render_negative_topics(snapshot)
    with tabs[3]:
        render_retrieval_evaluation(snapshot)
    with tabs[4]:
        render_rag_summary_demo()
    with tabs[5]:
        render_ai_analyst_demo()
    with tabs[6]:
        render_quality_and_safety(snapshot)


if __name__ == "__main__":
    main()
