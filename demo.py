"""
Data Cleaning Agent — Arena UI
================================
Gradio Arena UI for benchmarking AI data-cleaning agents.

- Locally : python demo.py  ->  http://localhost:7861
- Render  : python app.py   ->  http://0.0.0.0:$PORT (default 10000)

API key priority:
  1. GROQ_API_KEY env var
  2. OPENAI_API_KEY env var
  3. Visitor-provided key in the UI field
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
import time
from datetime import datetime
from queue import Empty, Queue
from typing import Generator, Optional

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from app.custom_dataset import (
    DatasetMetadata,
    classify_dataset,
    export_df_to_csv_file,
    load_and_validate_csv,
)
from app.datasets import DatasetRegistry
from app.environment import DataCleaningEnv
from app.exceptions import DatasetLoadError
from app.models import ActionType, DifficultyLevel

# ── Shared environment instance (thread-safe via _env_lock) ───────────────────
_registry = DatasetRegistry()
_env = DataCleaningEnv(registry=_registry)
_env_lock = threading.Lock()
_EXPORT_DIR = tempfile.mkdtemp(prefix="dca_arena_exports_")

# ── API keys ──────────────────────────────────────────────────────────────────
_SERVER_GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
_SERVER_OAI_KEY = os.environ.get("OPENAI_API_KEY", "")

# ── Model registry (order preserved for UI cards) ─────────────────────────────
MODELS: dict[str, dict] = {
    "⚙️ Deterministic Baseline": {
        "type": "baseline",
        "short_name": "Deterministic Baseline",
        "provider": "Rule-based Agent",
        "clean_filename": "Deterministic Baseline Cleaned.csv",
        "color": "#10b981",
    },
    "🤖 GPT-OSS 20B (Groq – fast)": {
        "type": "llm",
        "short_name": "GPT-OSS 20B",
        "provider": "Groq · 20B",
        "model": "openai/gpt-oss-20b",
        "base_url": "https://api.groq.com/openai/v1",
        "server_key": _SERVER_GROQ_KEY,
        "clean_filename": "GPT-OSS 20B Cleaned.csv",
        "color": "#3b82f6",
    },
    "🧠 GPT-OSS 120B (Groq – smart)": {
        "type": "llm",
        "short_name": "GPT-OSS 120B",
        "provider": "Groq · 120B",
        "model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1",
        "server_key": _SERVER_GROQ_KEY,
        "clean_filename": "GPT-OSS 120B Cleaned.csv",
        "color": "#8b5cf6",
    },
}

MODEL_NAMES = list(MODELS.keys())

DATASET_CHOICE_MAP: dict[str, str] = {
    "Easy (~50 rows · 15 steps)": "easy",
    "Medium (~200 rows · 30 steps)": "medium",
    "Hard (~500 rows · 60 steps)": "hard",
    "Upload CSV (Your own dataset)": "custom",
}

DIFFICULTY_LABELS: dict[str, str] = {
    "Easy (~50 rows · 15 steps)": "easy",
    "Medium (~200 rows · 30 steps)": "medium",
    "Hard (~500 rows · 60 steps)": "hard",
}

COMPARISON_CATEGORIES = ["Total Score", "Cell Acc.", "Null Handling", "Row Integrity"]


# ═════════════════════════════════════════════════════════════════════════════
# HTML Table & Card Renderers
# ═════════════════════════════════════════════════════════════════════════════

def _resolve_key(model_cfg: dict, visitor_key: str) -> str:
    """Return server secret if available, otherwise fall back to visitor key."""
    return model_cfg.get("server_key") or (visitor_key or "").strip()


def _get_sample_dataset(difficulty_str: str) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load an untouched sample dataset and its metadata."""
    diff = DifficultyLevel(difficulty_str)
    df = _registry.get_dirty(diff)
    rows, cols = df.shape
    _, max_steps, label, _ = classify_dataset(rows)
    meta = DatasetMetadata(
        filename=f"{diff.value}_dirty.csv",
        rows=rows,
        columns=cols,
        column_names=[str(c) for c in df.columns],
        difficulty=diff,
        max_steps=max_steps,
        classification_label=label,
        is_custom=False,
        warning=None,
    )
    return df, meta


def _render_df_table_html(df: pd.DataFrame, max_rows: int = 10) -> str:
    """Render a DataFrame preview as a crisp Midnight Navy HTML table."""
    if df is None or df.empty:
        return '<div class="dca-empty-box">No rows to display.</div>'

    head = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in head.columns)
    body_rows = []
    for _, row in head.iterrows():
        cells = []
        for val in row:
            if pd.isna(val) or str(val).strip() == "":
                cells.append('<td class="dca-cell-null">null</td>')
            elif str(val) != str(val).strip():
                cells.append(f'<td class="dca-cell-warn" title="Leading/trailing whitespace">{html.escape(repr(str(val))[1:-1])}</td>')
            else:
                cells.append(f"<td>{html.escape(str(val))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return f"""
    <div class="dca-table-wrap">
      <table class="dca-table">
        <thead><tr>{headers}</tr></thead>
        <tbody>{''.join(body_rows)}</tbody>
      </table>
    </div>
    """


def _render_log_terminal_html(entries: list[dict]) -> str:
    """Render color-coded terminal-style Live Action Log."""
    if not entries:
        return """
        <div class="dca-terminal">
          <div class="dca-log-muted">Real-time execution trace will stream here…</div>
        </div>
        """

    rendered = []
    for e in entries[-150:]:
        ts = html.escape(e.get("ts", ""))
        model = html.escape(e.get("model", ""))
        text = html.escape(e.get("text", ""))
        kind = e.get("kind", "info")

        if kind == "error":
            cls = "dca-log-err"
        elif kind == "success":
            cls = "dca-log-ok"
        elif kind == "warn":
            cls = "dca-log-warn"
        elif kind == "action":
            cls = "dca-log-action"
        elif kind == "divider":
            cls = "dca-log-div"
        else:
            cls = "dca-log-info"

        rendered.append(
            f'<div class="dca-log-line {cls}">'
            f'<span class="dca-log-ts">[{ts}]</span> '
            f'<span class="dca-log-src">[{model}]</span> '
            f'<span class="dca-log-msg">{text}</span>'
            f'</div>'
        )
    return f'<div class="dca-terminal">{"".join(rendered)}</div>'


def _render_status_pill(status: str, detail: str = "") -> str:
    cls = {
        "ready": "dca-status-ready",
        "running": "dca-status-running",
        "done": "dca-status-done",
        "error": "dca-status-error",
    }.get(status, "dca-status-ready")
    label = detail or status.capitalize()
    return f'<span class="dca-status-pill {cls}"><span class="dca-dot"></span>{html.escape(label)}</span>'


def _render_dataset_preview_header(
    meta: Optional[DatasetMetadata],
    error_msg: Optional[str] = None,
) -> str:
    if error_msg:
        return f"""
        <div class="dca-alert dca-alert-error">
          <strong>Invalid CSV Upload</strong> — {html.escape(error_msg)}
        </div>
        """
    if meta is None:
        return """
        <div class="dca-alert dca-alert-muted">
          Upload a <code>.csv</code> file above to inspect its first 10 rows, auto-classify difficulty, and run the Arena.
        </div>
        """

    diff_color = {
        DifficultyLevel.easy: "dca-badge-green",
        DifficultyLevel.medium: "dca-badge-blue",
        DifficultyLevel.hard: "dca-badge-purple",
    }[meta.difficulty]
    source_tag = "Custom CSV" if meta.is_custom else meta.difficulty.value.capitalize()
    warn = (
        f'<div class="dca-warning-note">⚠️ {html.escape(meta.warning)}</div>'
        if meta.warning
        else ""
    )
    return f"""
    <div class="dca-ds-bar">
      <div class="dca-ds-bar-left">
        <span class="dca-ds-title">Selected Dataset: <strong>{html.escape(source_tag)}</strong> ({html.escape(meta.filename)})</span>
        <span class="dca-badge {diff_color}">{html.escape(meta.classification_label)}</span>
      </div>
      <div class="dca-ds-pills">
        <span class="dca-mini-pill">Rows: <strong>{meta.rows:,}</strong></span>
        <span class="dca-mini-pill">Columns: <strong>{meta.columns}</strong></span>
        <span class="dca-mini-pill">Max Steps: <strong>{meta.max_steps}</strong></span>
      </div>
    </div>
    {warn}
    """


def _render_arena_summary_html(
    meta: Optional[DatasetMetadata],
    selected_models: list[str],
) -> str:
    ds_name = meta.difficulty.value.capitalize() if meta else "—"
    ds_badge_cls = {
        DifficultyLevel.easy: "dca-badge-green",
        DifficultyLevel.medium: "dca-badge-blue",
        DifficultyLevel.hard: "dca-badge-purple",
    }.get(meta.difficulty, "dca-badge-slate") if meta else "dca-badge-slate"
    dims = f"{meta.rows:,} × {meta.columns}" if meta else "—"
    steps = str(meta.max_steps) if meta else "—"
    eval_mode = (
        "Intrinsic Quality"
        if (meta and meta.is_custom)
        else "Multi-metric Reward"
    )
    return f"""
    <div class="dca-side-card">
      <div class="dca-side-title">📊 Arena Summary</div>
      <div class="dca-kv-row">
        <span>Dataset</span>
        <span class="dca-badge {ds_badge_cls}">{html.escape(ds_name)}</span>
      </div>
      <div class="dca-kv-row">
        <span>Rows × Columns</span>
        <strong>{html.escape(dims)}</strong>
      </div>
      <div class="dca-kv-row">
        <span>Max Steps</span>
        <strong>{html.escape(steps)}</strong>
      </div>
      <div class="dca-kv-row">
        <span>Selected Models</span>
        <strong>{len(selected_models or [])}</strong>
      </div>
      <div class="dca-kv-row" style="border-bottom:none">
        <span>Evaluation</span>
        <strong>{html.escape(eval_mode)}</strong>
      </div>
    </div>
    <div class="dca-side-card" style="margin-top:14px">
      <div class="dca-side-title">⚡ How It Works</div>
      <div class="dca-step-item"><span class="dca-step-num">1</span><div><strong>Select or upload a dataset</strong><br/><span>Choose Easy, Medium, Hard, or upload your own CSV.</span></div></div>
      <div class="dca-step-item"><span class="dca-step-num">2</span><div><strong>Select AI models / agents</strong><br/><span>Pick one or more agents to compete.</span></div></div>
      <div class="dca-step-item"><span class="dca-step-num">3</span><div><strong>Run the arena</strong><br/><span>Agents clean the dataset step by step.</span></div></div>
      <div class="dca-step-item" style="margin-bottom:0"><span class="dca-step-num">4</span><div><strong>Compare results</strong><br/><span>View metrics, leaderboard, and download cleaned CSVs.</span></div></div>
    </div>
    """


def _render_results_summary_strip(
    meta: Optional[DatasetMetadata],
    results: dict[str, dict],
    total_elapsed: float,
) -> str:
    ds_file = meta.filename if meta else "—"
    diff_str = f"{meta.difficulty.value.capitalize()} ({meta.rows:,} rows)" if meta else "—"
    agents_count = len(results)
    total_steps = sum(r.get("steps", 0) for r in results.values())
    return f"""
    <div class="dca-strip">
      <div class="dca-strip-item">
        <span class="dca-strip-label">Dataset</span>
        <span class="dca-strip-val">{html.escape(ds_file)}</span>
      </div>
      <div class="dca-strip-item">
        <span class="dca-strip-label">Difficulty</span>
        <span class="dca-strip-val">{html.escape(diff_str)}</span>
      </div>
      <div class="dca-strip-item">
        <span class="dca-strip-label">Agents Evaluated</span>
        <span class="dca-strip-val">{agents_count}</span>
      </div>
      <div class="dca-strip-item">
        <span class="dca-strip-label">Total Steps</span>
        <span class="dca-strip-val">{total_steps}</span>
      </div>
      <div class="dca-strip-item">
        <span class="dca-strip-label">Execution Time</span>
        <span class="dca-strip-val">{total_elapsed:.1f} s</span>
      </div>
    </div>
    """


def _render_performance_summary_html(results: dict[str, dict]) -> str:
    if not results:
        return """
        <div class="dca-alert dca-alert-muted">
          Run the Arena to compare agent rankings, steps, execution time, and accuracy.
        </div>
        """

    completed = sorted(
        [r for r in results.values() if r["status"] == "completed"],
        key=lambda x: x["score"],
        reverse=True,
    )
    failed = [r for r in results.values() if r["status"] != "completed"]

    cards = []
    for idx, r in enumerate(completed):
        cfg = MODELS[r["model"]]
        rank_num = idx + 1
        is_best = idx == 0
        card_cls = "dca-perf-card dca-perf-winner" if is_best else "dca-perf-card"
        best_pill = (
            '<div class="dca-best-pill">🏆 Best Performer</div>' if is_best else ""
        )
        cell_acc = r["sub_scores"][2]
        cards.append(f"""
        <div class="{card_cls}">
          <div class="dca-perf-top">
            <span class="dca-rank-badge">{rank_num}</span>
            <span class="dca-score-pill">{r['score']:.3f}</span>
          </div>
          <div class="dca-perf-name">{html.escape(cfg['short_name'])}</div>
          <div class="dca-perf-prov">{html.escape(cfg['provider'])}</div>
          {best_pill}
          <div class="dca-perf-metrics">
            <div><span>Steps</span><strong>{r['steps']}</strong></div>
            <div><span>Time</span><strong>{r['elapsed']:.1f} s</strong></div>
            <div><span>Cell Acc.</span><strong>{cell_acc:.2f}</strong></div>
          </div>
        </div>
        """)

    for r in failed:
        cfg = MODELS[r["model"]]
        err = html.escape(r.get("error") or "Failed")
        cards.append(f"""
        <div class="dca-perf-card dca-perf-failed">
          <div class="dca-perf-top">
            <span class="dca-rank-badge">—</span>
            <span class="dca-badge dca-badge-red">Failed</span>
          </div>
          <div class="dca-perf-name">{html.escape(cfg['short_name'])}</div>
          <div class="dca-perf-prov">{html.escape(cfg['provider'])}</div>
          <div class="dca-perf-err">{err}</div>
        </div>
        """)

    return f'<div class="dca-perf-grid">{"".join(cards)}</div>'


def _leaderboard(results: dict[str, dict]) -> pd.DataFrame:
    """Return structured leaderboard DataFrame (also used by unit tests)."""
    cols = ["Rank", "Agent", "Total Score", "Row (20%)", "Null (20%)", "Cell/Format (60%)", "Steps", "Time (s)", "Status"]
    if not results:
        return pd.DataFrame(columns=cols)
    completed = sorted(
        [r for r in results.values() if r["status"] == "completed"],
        key=lambda x: x["score"],
        reverse=True,
    )
    failed = [r for r in results.values() if r["status"] != "completed"]
    rows = []
    for idx, r in enumerate(completed):
        sub = r["sub_scores"]
        rows.append({
            "Rank": f"#{idx + 1}",
            "Agent": r["model"],
            "Total Score": f"{r['score']:.4f}",
            "Row (20%)": f"{sub[0]:.3f}",
            "Null (20%)": f"{sub[1]:.3f}",
            "Cell/Format (60%)": f"{sub[2]:.3f}",
            "Steps": f"{r['steps']}/{r['max_steps']}",
            "Time (s)": f"{r['elapsed']:.1f}",
            "Status": "✅ Completed",
        })
    for r in failed:
        rows.append({
            "Rank": "—",
            "Agent": r["model"],
            "Total Score": "—",
            "Row (20%)": "—",
            "Null (20%)": "—",
            "Cell/Format (60%)": "—",
            "Steps": "—",
            "Time (s)": "—",
            "Status": "❌ Failed",
        })
    return pd.DataFrame(rows, columns=cols)


def _chart(results: dict[str, dict]) -> go.Figure:
    bg = "#111B2E"
    completed = sorted(
        [r for r in results.values() if r["status"] == "completed"],
        key=lambda x: x["score"],
        reverse=True,
    )
    if not completed:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Agent comparison will appear after running", font=dict(color="#94A3B8", size=14)),
            plot_bgcolor=bg,
            paper_bgcolor=bg,
            font=dict(color="#F1F5F9", family="Inter, sans-serif"),
            height=300,
            margin=dict(t=45, b=30, l=40, r=15),
        )
        return fig

    palette = ["#6366F1", "#8B5CF6", "#22D3EE", "#22C55E"]
    fig = go.Figure()
    for idx, r in enumerate(completed):
        cfg = MODELS[r["model"]]
        row_s, null_s, cell_s = r["sub_scores"]
        vals = [round(r["score"], 3), round(cell_s, 3), round(null_s, 3), round(row_s, 3)]
        bar_colors = palette if len(completed) == 1 else palette[idx % len(palette)]
        fig.add_trace(go.Bar(
            name=cfg["short_name"],
            x=COMPARISON_CATEGORIES,
            y=vals,
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
            textfont=dict(size=11, color="#F1F5F9"),
            marker_color=bar_colors,
        ))

    fig.update_layout(
        barmode="group",
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color="#94A3B8", size=12, family="Inter, sans-serif"),
        legend=dict(bgcolor="#0D1728", bordercolor="#263449", borderwidth=1, orientation="h", y=-0.22),
        xaxis=dict(gridcolor="#1C2A40"),
        yaxis=dict(gridcolor="#1C2A40", range=[0, 1.18], title="Score"),
        height=310,
        margin=dict(t=25, b=55, l=40, r=15),
    )
    return fig


def _build_cleaned_cards_updates(
    original_df: Optional[pd.DataFrame],
    original_meta: Optional[DatasetMetadata],
    results: dict[str, dict],
) -> list:
    """
    Build updates for Original Dataset card + each Model card:
    Original: (col_visible, header_html, table_html, dl_btn)
    Each Model: (col_visible, header_html, table_html, dl_btn)
    """
    updates = []

    # Card 0: Original Dataset
    if original_df is not None and original_meta is not None:
        orig_path = export_df_to_csv_file(original_df, "Original Dataset.csv", _EXPORT_DIR)
        orig_header = f"""
        <div class="dca-clean-head">
          <div>
            <div class="dca-clean-name">📄 Original Dataset.csv</div>
            <div class="dca-clean-sub">Rows: {original_meta.rows:,} · Columns: {original_meta.columns}</div>
          </div>
          <span class="dca-badge dca-badge-red">Raw (Uncleaned)</span>
        </div>
        """
        updates.extend([
            gr.update(visible=True),
            orig_header,
            _render_df_table_html(original_df, max_rows=5),
            gr.update(value=orig_path, visible=True, label="⬇️ Download Original CSV"),
        ])
    else:
        updates.extend([gr.update(visible=False), "", "", gr.update(value=None, visible=False)])

    # Cards 1..N: Each competing agent
    for name in MODEL_NAMES:
        cfg = MODELS[name]
        r = results.get(name)
        if r is None:
            updates.extend([gr.update(visible=False), "", "", gr.update(value=None, visible=False)])
            continue

        if r["status"] != "completed" or r["cleaned_df"] is None:
            err_msg = html.escape(r.get("error") or "Agent failed to complete.")
            header = f"""
            <div class="dca-clean-head">
              <div>
                <div class="dca-clean-name">{html.escape(cfg['clean_filename'])}</div>
                <div class="dca-clean-sub">{html.escape(cfg['provider'])}</div>
              </div>
              <span class="dca-badge dca-badge-red">Failed</span>
            </div>
            """
            updates.extend([
                gr.update(visible=True),
                header,
                f'<div class="dca-alert dca-alert-error">{err_msg}</div>',
                gr.update(value=None, visible=False),
            ])
            continue

        df_clean: pd.DataFrame = r["cleaned_df"]
        c_rows, c_cols = df_clean.shape
        csv_path = export_df_to_csv_file(df_clean, cfg["clean_filename"], _EXPORT_DIR)
        header = f"""
        <div class="dca-clean-head">
          <div>
            <div class="dca-clean-name">{html.escape(cfg['clean_filename'])}</div>
            <div class="dca-clean-sub">Rows: {c_rows:,} · Columns: {c_cols}</div>
          </div>
          <span class="dca-badge dca-badge-green">Cleaned (Score: {r['score']:.3f})</span>
        </div>
        """
        updates.extend([
            gr.update(visible=True),
            header,
            _render_df_table_html(df_clean, max_rows=5),
            gr.update(value=csv_path, visible=True, label=f"⬇️ Download {cfg['clean_filename']}"),
        ])

    return updates


# ═════════════════════════════════════════════════════════════════════════════
# Event callbacks for dataset & navigation
# ═════════════════════════════════════════════════════════════════════════════

def on_dataset_change(
    dataset_choice: str,
    uploaded_file: Optional[str],
    selected_models: list[str],
):
    """Handle switching between Easy, Medium, Hard, and Upload CSV."""
    mode = DATASET_CHOICE_MAP.get(dataset_choice, "easy")
    is_custom = mode == "custom"

    if is_custom:
        if not uploaded_file:
            return (
                None,
                gr.update(visible=True),
                _render_dataset_preview_header(None),
                '<div class="dca-empty-box">No custom CSV uploaded yet.</div>',
                gr.update(value=None, visible=False),
                _render_arena_summary_html(None, selected_models),
            )
        try:
            df, meta = load_and_validate_csv(uploaded_file)
            orig_path = export_df_to_csv_file(df, f"Original {meta.filename}", _EXPORT_DIR)
            return (
                {"df": df, "meta": meta},
                gr.update(visible=True),
                _render_dataset_preview_header(meta),
                _render_df_table_html(df, max_rows=10),
                gr.update(value=orig_path, visible=True, label="⬇️ Download CSV"),
                _render_arena_summary_html(meta, selected_models),
            )
        except DatasetLoadError as e:
            return (
                None,
                gr.update(visible=True),
                _render_dataset_preview_header(None, error_msg=str(e)),
                "",
                gr.update(value=None, visible=False),
                _render_arena_summary_html(None, selected_models),
            )

    df, meta = _get_sample_dataset(mode)
    orig_path = export_df_to_csv_file(df, "Original Dataset.csv", _EXPORT_DIR)
    return (
        {"df": df, "meta": meta},
        gr.update(visible=False),
        _render_dataset_preview_header(meta),
        _render_df_table_html(df, max_rows=10),
        gr.update(value=orig_path, visible=True, label="⬇️ Download CSV"),
        _render_arena_summary_html(meta, selected_models),
    )


def on_models_change(dataset_payload, selected_models: list[str]):
    meta = dataset_payload["meta"] if dataset_payload and "meta" in dataset_payload else None
    return _render_arena_summary_html(meta, selected_models)


def on_clear_upload():
    return None


def on_nav_switch(view_name: str):
    """Switch main content panel and update active sidebar navigation state."""
    return (
        gr.update(visible=(view_name == "arena")),
        gr.update(visible=(view_name == "results")),
        gr.update(visible=(view_name == "about")),
        gr.update(elem_classes=["dca-nav-btn", "dca-nav-active"] if view_name == "arena" else ["dca-nav-btn"]),
        gr.update(elem_classes=["dca-nav-btn", "dca-nav-active"] if view_name == "results" else ["dca-nav-btn"]),
        gr.update(elem_classes=["dca-nav-btn", "dca-nav-active"] if view_name == "about" else ["dca-nav-btn"]),
    )


# ═════════════════════════════════════════════════════════════════════════════
# LLM & Baseline action choosers
# ═════════════════════════════════════════════════════════════════════════════

def _parse_action(text: str) -> tuple[str, dict]:
    text = text.strip()
    if "```" in text:
        text = re.sub(r"```[a-z]*", "", text).replace("```", "").strip()
    try:
        data = json.loads(text)
        return data.get("action_type", ""), data.get("params", {})
    except json.JSONDecodeError:
        m = re.search(r'\{[^{}]*"action_type"[^{}]*\}', text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group())
                return data.get("action_type", ""), data.get("params", {})
            except json.JSONDecodeError:
                pass
    return "", {}


def _llm_pick_action(
    client,
    model_id: str,
    state: list,
    step: int,
    max_steps: int,
) -> tuple[tuple[str, dict], str]:
    preview = state[:8]
    df = pd.DataFrame(state)
    null_counts = df.isnull().sum().to_dict()
    has_nulls = {k: int(v) for k, v in null_counts.items() if v > 0}

    prompt = (
        "You are a data cleaning agent. You MUST return a cleaning action as JSON.\n\n"
        f"Data sample (first 8 rows):\n{json.dumps(preview, default=str)}\n\n"
        f"Columns with missing values: {json.dumps(has_nulls)}\n"
        f"Step: {step}/{max_steps}\n\n"
        "RULES:\n"
        "- You MUST always return a cleaning action. NEVER return 'done'.\n"
        "- Pick the most impactful action based on the data issues you see.\n"
        "- Priority: 1) drop_duplicates  2) fill_missing  3) strip_whitespace\n"
        "- Key is always 'column', never 'column_name'\n"
        "- Only use columns that exist in the data\n\n"
        "Available actions:\n"
        '  drop_duplicates   -> {"action_type": "drop_duplicates", "params": {}}\n'
        '  fill_missing      -> {"action_type": "fill_missing", "params": {"column": "col", "strategy": "mean"}}\n'
        '  strip_whitespace  -> {"action_type": "strip_whitespace", "params": {"column": "col"}}\n'
        '  cast_column       -> {"action_type": "cast_column", "params": {"column": "col", "dtype": "int"}}\n'
        '  rename_column     -> {"action_type": "rename_column", "params": {"old_name": "old", "new_name": "new"}}\n'
        '  drop_column       -> {"action_type": "drop_column", "params": {"column": "col"}}\n\n'
        "Respond with ONLY a single JSON object. No explanation. No markdown. Example:\n"
        '{"action_type": "fill_missing", "params": {"column": "age", "strategy": "mean"}}'
    )
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=100,
    )
    raw = resp.choices[0].message.content.strip()
    return _parse_action(raw), raw


def _baseline_pick_action(state: list, step: int) -> tuple[str, dict]:
    cols = list(state[0].keys()) if state else []
    sequence: list[tuple[str, dict]] = [("drop_duplicates", {})]
    for col in cols:
        sequence.append(("strip_whitespace", {"column": col}))
    for col in cols:
        sequence.append(("fill_missing", {"column": col, "strategy": "mode"}))
    idx = step - 1
    return sequence[idx] if idx < len(sequence) else ("drop_duplicates", {})


# ═════════════════════════════════════════════════════════════════════════════
# Episode & Arena Runner
# ═════════════════════════════════════════════════════════════════════════════

def _now_ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _run_episode(
    model_name: str,
    model_cfg: dict,
    difficulty: DifficultyLevel,
    max_steps_override: Optional[int],
    custom_df: Optional[pd.DataFrame],
    visitor_key: str,
    q: Queue,
) -> None:
    def log(text: str, kind: str = "info"):
        q.put({"type": "log", "model": model_name, "text": text, "ts": _now_ts(), "kind": kind})

    def fail(reason: str):
        q.put({"type": "error", "model": model_name, "text": reason, "ts": _now_ts(), "kind": "error"})
        q.put({
            "type": "result",
            "model": model_name,
            "status": "failed",
            "error": reason,
            "score": 0.0,
            "sub_scores": [0.0, 0.0, 0.0],
            "steps": 0,
            "max_steps": max_steps_override or 0,
            "elapsed": 0.0,
            "cleaned_df": None,
        })

    client = None
    if model_cfg["type"] == "llm":
        api_key = _resolve_key(model_cfg, visitor_key)
        if not api_key:
            fail("No API key available. Set GROQ_API_KEY or enter a key in Configuration.")
            return
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=model_cfg["base_url"])
        except Exception as e:
            fail(f"LLM client initialization failed: {e}")
            return

    start = time.time()
    with _env_lock:
        try:
            if custom_df is not None:
                obs = _env.reset_custom(custom_df, difficulty, max_steps=max_steps_override)
            else:
                obs = _env.reset(difficulty)
        except Exception as e:
            fail(f"Environment reset failed: {e}")
            return
        max_steps = obs.info.max_steps
        state = obs.state
        done = obs.done

    mode_label = "custom" if custom_df is not None else difficulty.value
    log(f"Started cleaning with {model_cfg['short_name']} | difficulty={mode_label} | max_steps={max_steps}", "info")

    step = 0
    consecutive_llm_failures = 0
    while not done and step < max_steps:
        step += 1
        try:
            if model_cfg["type"] == "baseline":
                action_type, params = _baseline_pick_action(state, step)
                time.sleep(0.08)
            else:
                (action_type, params), raw_resp = _llm_pick_action(
                    client, model_cfg["model"], state, step, max_steps
                )
                consecutive_llm_failures = 0
                log(f"LLM response: {raw_resp[:100]}", "info")
                time.sleep(0.35)
        except Exception as e:
            consecutive_llm_failures += 1
            log(f"Step {step:2d}: choice failed ({e})", "warn")
            if model_cfg["type"] == "llm" and consecutive_llm_failures >= 3:
                fail(f"Aborted after 3 consecutive LLM API errors: {e}")
                return
            action_type, params = "drop_duplicates", {}

        if not action_type or action_type == "done":
            log(f"Step {step:2d}: invalid/'done' action — fallback drop_duplicates", "warn")
            action_type, params = "drop_duplicates", {}

        with _env_lock:
            try:
                obs = _env.step(ActionType(action_type), params)
                reward = obs.reward
                done = obs.done
                state = obs.state
            except Exception as e:
                log(f"Step {step:2d}: {action_type} skipped ({e})", "warn")
                continue

        p = json.dumps(params) if params else "{}"
        kind = "success" if reward > 0.001 else ("warn" if reward < -0.001 else "action")
        log(f"Step {step:2d}: {action_type}({p})  reward={reward:+.4f}", kind)

    with _env_lock:
        final_score, row_s, null_s, cell_s = _env.get_score_breakdown()
        cleaned_df = _env.get_current_df()

    elapsed = time.time() - start
    sub = [round(row_s, 3), round(null_s, 3), round(cell_s, 3)]
    log(f"Completed | score={final_score:.4f} | steps={step}/{max_steps} | time={elapsed:.1f}s", "success")
    q.put({
        "type": "result",
        "model": model_name,
        "status": "completed",
        "error": None,
        "score": final_score,
        "sub_scores": sub,
        "steps": step,
        "max_steps": max_steps,
        "elapsed": elapsed,
        "cleaned_df": cleaned_df,
    })


def run_arena(
    dataset_payload,
    dataset_choice: str,
    visitor_key: str,
    model_choices: list[str],
) -> Generator:
    """
    Yields:
      (arena_view_upd, results_view_upd, about_view_upd,
       nav_arena_upd, nav_results_upd, nav_about_upd, run_btn_upd,
       arena_status_pill, results_status_pill, summary_strip_html,
       perf_summary_html, chart_fig, log_html, *cleaned_card_updates)
    """
    mode = DATASET_CHOICE_MAP.get(dataset_choice, "easy")
    is_custom = mode == "custom"

    nav_arena_active = (
        gr.update(elem_classes=["dca-nav-btn", "dca-nav-active"]),
        gr.update(elem_classes=["dca-nav-btn"]),
        gr.update(elem_classes=["dca-nav-btn"]),
    )
    nav_results_active = (
        gr.update(elem_classes=["dca-nav-btn"]),
        gr.update(elem_classes=["dca-nav-btn", "dca-nav-active"]),
        gr.update(elem_classes=["dca-nav-btn"]),
    )
    btn_idle = gr.update(value="🚀  Start Arena", interactive=True)
    btn_running = gr.update(value="⏳  Running Arena…", interactive=False)

    if not model_choices:
        empty_cards = _build_cleaned_cards_updates(None, None, {})
        yield (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            *nav_arena_active,
            btn_idle,
            _render_status_pill("error", "Select at least one agent"),
            _render_status_pill("error", "Error"),
            "",
            _render_performance_summary_html({}),
            _chart({}),
            _render_log_terminal_html([{"ts": _now_ts(), "model": "Arena", "text": "Select at least one model/agent before starting.", "kind": "warn"}]),
            *empty_cards,
        )
        return

    if is_custom:
        if not dataset_payload or "df" not in dataset_payload:
            empty_cards = _build_cleaned_cards_updates(None, None, {})
            yield (
                gr.update(visible=True),
                gr.update(visible=False),
                gr.update(visible=False),
                *nav_arena_active,
                btn_idle,
                _render_status_pill("error", "Upload a valid CSV first"),
                _render_status_pill("error", "Error"),
                "",
                _render_performance_summary_html({}),
                _chart({}),
                _render_log_terminal_html([{"ts": _now_ts(), "model": "Arena", "text": "Please upload a valid CSV file first.", "kind": "warn"}]),
                *empty_cards,
            )
            return
        original_df: pd.DataFrame = dataset_payload["df"].copy(deep=True)
        meta: DatasetMetadata = dataset_payload["meta"]
        difficulty = meta.difficulty
        max_steps_override = meta.max_steps
        custom_df = original_df
    else:
        original_df, meta = _get_sample_dataset(mode)
        difficulty = meta.difficulty
        max_steps_override = None
        custom_df = None

    q: Queue = Queue()
    results: dict[str, dict] = {}
    entries: list[dict] = []
    run_start = time.time()

    def _runner():
        for name in model_choices:
            cfg = MODELS[name]
            q.put({"type": "log", "model": "Arena", "ts": _now_ts(), "kind": "divider",
                   "text": f"──────────  {cfg['short_name']}  ──────────"})
            _run_episode(
                name,
                cfg,
                difficulty,
                max_steps_override,
                custom_df.copy(deep=True) if custom_df is not None else None,
                visitor_key,
                q,
            )
        q.put({"type": "done"})

    threading.Thread(target=_runner, daemon=True).start()

    yield (
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        *nav_results_active,
        btn_running,
        _render_status_pill("running", "Running Arena…"),
        _render_status_pill("running", f"Running ({len(model_choices)})…"),
        _render_results_summary_strip(meta, results, 0.0),
        _render_performance_summary_html(results),
        _chart(results),
        _render_log_terminal_html(entries),
        *_build_cleaned_cards_updates(original_df, meta, results),
    )

    while True:
        try:
            ev = q.get(timeout=90)
        except Empty:
            entries.append({"ts": _now_ts(), "model": "Arena", "text": "Timed out waiting for agent response.", "kind": "error"})
            break

        if ev["type"] == "done":
            break
        elif ev["type"] in ("log", "error"):
            entries.append({
                "ts": ev["ts"],
                "model": ev["model"],
                "text": ev["text"],
                "kind": "error" if ev["type"] == "error" else ev.get("kind", "info"),
            })
            yield (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                *nav_results_active,
                btn_running,
                _render_status_pill("running", "Running Arena…"),
                _render_status_pill("running", "Running…"),
                _render_results_summary_strip(meta, results, time.time() - run_start),
                _render_performance_summary_html(results),
                _chart(results),
                _render_log_terminal_html(entries),
                *_build_cleaned_cards_updates(original_df, meta, results),
            )
        elif ev["type"] == "result":
            results[ev["model"]] = ev
            yield (
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(visible=False),
                *nav_results_active,
                btn_running,
                _render_status_pill("running", "Running Arena…"),
                _render_status_pill("running", "Updating…"),
                _render_results_summary_strip(meta, results, time.time() - run_start),
                _render_performance_summary_html(results),
                _chart(results),
                _render_log_terminal_html(entries),
                *_build_cleaned_cards_updates(original_df, meta, results),
            )

    total_elapsed = time.time() - run_start
    completed_count = sum(1 for r in results.values() if r["status"] == "completed")
    final_pill = (
        _render_status_pill("done", "✓ Completed")
        if completed_count > 0
        else _render_status_pill("error", "Failed")
    )
    yield (
        gr.update(visible=False),
        gr.update(visible=True),
        gr.update(visible=False),
        *nav_results_active,
        btn_idle,
        _render_status_pill("ready", "Arena Ready"),
        final_pill,
        _render_results_summary_strip(meta, results, total_elapsed),
        _render_performance_summary_html(results),
        _chart(results),
        _render_log_terminal_html(entries),
        *_build_cleaned_cards_updates(original_df, meta, results),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Reference-Aligned Dark Navy / Purple / Blue SaaS Theme CSS
# ═════════════════════════════════════════════════════════════════════════════

CSS = """
:root, .gradio-container {
  --bg-main: #080D19;
  --bg-sidebar: #0B1220;
  --bg-card: #111B2E;
  --bg-elevated: #172338;
  --bg-input: #0D1728;
  --bg-hover: #1C2A40;
  --indigo: #6366F1;
  --violet: #8B5CF6;
  --cyan: #22D3EE;
  --blue: #3B82F6;
  --text-primary: #F1F5F9;
  --text-secondary: #94A3B8;
  --text-muted: #64748B;
  --border-default: #263449;
  --success: #22C55E;
  --warning: #F59E0B;
  --error: #F87171;

  /* Override Gradio 4 default grey CSS variables */
  --body-background-fill: #080D19 !important;
  --background-fill-primary: #111B2E !important;
  --background-fill-secondary: #0D1728 !important;
  --block-background-fill: #111B2E !important;
  --block-border-color: #263449 !important;
  --block-label-background-fill: #172338 !important;
  --block-label-border-color: #263449 !important;
  --block-label-text-color: #94A3B8 !important;
  --block-title-text-color: #F1F5F9 !important;
  --border-color-primary: #263449 !important;
  --border-color-accent: #6366F1 !important;
  --input-background-fill: #0D1728 !important;
  --input-border-color: #263449 !important;
  --input-border-color-focus: #6366F1 !important;
  --button-primary-background-fill: #6366F1 !important;
  --button-primary-background-fill-hover: #4F46E5 !important;
  --button-primary-border-color: #818CF8 !important;
  --button-primary-text-color: #FFFFFF !important;
  --button-secondary-background-fill: #172338 !important;
  --button-secondary-background-fill-hover: #1C2A40 !important;
  --button-secondary-border-color: #263449 !important;
  --button-secondary-text-color: #F1F5F9 !important;
  --color-accent: #6366F1 !important;
  --color-accent-soft: rgba(99, 102, 241, 0.14) !important;
  --body-text-color: #F1F5F9 !important;
  --body-text-color-subdued: #94A3B8 !important;
}

body, .gradio-container {
  background:
    radial-gradient(circle at 86% 6%, rgba(139, 92, 246, 0.12), transparent 34%),
    radial-gradient(circle at 14% 94%, rgba(34, 211, 238, 0.06), transparent 34%),
    #080D19 !important;
  color: #F1F5F9 !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.gradio-container {
  max-width: 1380px !important;
  margin: 0 auto !important;
  padding: 18px 22px 40px !important;
}

h1, h2, h3, h4, label, .gr-markdown {
  color: #F1F5F9 !important;
  font-weight: 600;
}

.gr-box, .gr-form, .gr-panel, .gr-group, .gr-accordion {
  background: #111B2E !important;
  border: 1px solid #263449 !important;
  border-radius: 12px !important;
  box-shadow: none !important;
}

.gr-group {
  padding: 16px 18px !important;
}

/* Accordion header */
.gr-accordion > .label-wrap {
  background: #172338 !important;
  border-bottom: 1px solid #263449 !important;
  padding: 10px 14px !important;
  border-radius: 12px 12px 0 0 !important;
}

/* Sidebar */
.dca-sidebar {
  background: #0B1220 !important;
  border: 1px solid #263449 !important;
  border-radius: 14px !important;
  padding: 18px 14px !important;
}

.dca-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding-bottom: 14px;
  border-bottom: 1px solid #263449;
  margin-bottom: 14px;
}
.dca-brand-icon { font-size: 1.4rem; }
.dca-brand-name { font-weight: 600; font-size: 0.96rem; line-height: 1.25; color: #F1F5F9; }
.dca-brand-sub { font-size: 0.72rem; color: #22D3EE; margin-top: 2px; font-weight: 500; }

.dca-nav-btn {
  width: 100% !important;
  justify-content: flex-start !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  color: #94A3B8 !important;
  border-radius: 10px !important;
  margin-bottom: 6px !important;
  font-weight: 500 !important;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
}
.dca-nav-btn:hover {
  background: #1C2A40 !important;
  border-color: #263449 !important;
  color: #F1F5F9 !important;
}
.dca-nav-active {
  background: rgba(99, 102, 241, 0.16) !important;
  border-color: #6366F1 !important;
  color: #F1F5F9 !important;
}

.dca-sidebar-footer {
  margin-top: 20px;
  padding: 12px;
  border-radius: 10px;
  background: #111B2E;
  border: 1px solid #263449;
  font-size: 0.74rem;
  color: #94A3B8;
}
.dca-sidebar-footer strong { color: #F1F5F9; font-weight: 600; }

/* Page headers */
.dca-page-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 14px;
}
.dca-h1 {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0;
  color: #F1F5F9;
}
.dca-h1-accent { color: #8B5CF6; }
.dca-sub { color: #94A3B8; font-size: 0.88rem; margin-top: 3px; font-weight: 400; }

.dca-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 500;
}
.dca-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.dca-status-ready { background: rgba(34, 197, 94, 0.14); color: #22C55E; border: 1px solid rgba(34, 197, 94, 0.38); }
.dca-status-done { background: rgba(34, 197, 94, 0.16); color: #22C55E; border: 1px solid rgba(34, 197, 94, 0.45); }
.dca-status-running { background: rgba(245, 158, 11, 0.14); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.4); }
.dca-status-error { background: rgba(248, 113, 113, 0.14); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.4); }

/* Numbered section headers */
.dca-step-head {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 10px;
}
.dca-step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 8px;
  background: rgba(99, 102, 241, 0.2);
  border: 1px solid #6366F1;
  color: #F1F5F9;
  font-size: 0.78rem;
  font-weight: 600;
  flex-shrink: 0;
}
.dca-step-title { font-weight: 600; font-size: 0.98rem; color: #F1F5F9; }
.dca-step-sub { font-size: 0.8rem; color: #94A3B8; font-weight: 400; }

/* Selectable cards for Dataset Radio & Model Checkboxes */
.dca-card-radio .wrap,
.dca-card-checks .wrap {
  display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)) !important;
  gap: 10px !important;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}

.dca-card-radio label,
.dca-card-checks label {
  background: #0D1728 !important;
  border: 1px solid #263449 !important;
  border-radius: 10px !important;
  padding: 10px 12px !important;
  margin: 0 !important;
  color: #F1F5F9 !important;
  font-weight: 500 !important;
  font-size: 0.84rem !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
  cursor: pointer !important;
}

.dca-card-radio label:hover,
.dca-card-checks label:hover {
  background: #1C2A40 !important;
  border-color: #3B82F6 !important;
}

.dca-card-radio label:has(input:checked),
.dca-card-checks label:has(input:checked),
.dca-card-radio label.selected,
.dca-card-checks label.selected {
  background: rgba(99, 102, 241, 0.14) !important;
  border-color: #6366F1 !important;
}

/* Dataset preview bar & tables */
.dca-ds-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding: 10px 14px;
  border-radius: 10px;
  background: #172338;
  border: 1px solid #263449;
  margin: 10px 0;
}
.dca-ds-bar-left { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.dca-ds-title { font-size: 0.86rem; color: #F1F5F9; font-weight: 500; }
.dca-ds-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.dca-mini-pill {
  background: #0D1728;
  border: 1px solid #263449;
  border-radius: 8px;
  padding: 3px 9px;
  font-size: 0.76rem;
  color: #94A3B8;
}
.dca-mini-pill strong { color: #22D3EE; font-weight: 600; }

.dca-table-wrap {
  overflow-x: auto;
  border: 1px solid #263449;
  border-radius: 10px;
  background: #0D1728;
}
.dca-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.81rem;
  text-align: left;
}
.dca-table th {
  background: #172338;
  color: #94A3B8;
  font-weight: 600;
  padding: 9px 12px;
  border-bottom: 1px solid #263449;
  white-space: nowrap;
}
.dca-table td {
  padding: 8px 12px;
  border-bottom: 1px solid rgba(38, 52, 73, 0.5);
  color: #F1F5F9;
  white-space: nowrap;
}
.dca-table tbody tr:nth-child(even) {
  background: #111B2E;
}
.dca-table tbody tr:hover {
  background: #1C2A40;
}
.dca-table tr:last-child td { border-bottom: none; }
.dca-cell-null { color: #F87171 !important; font-style: italic; background: rgba(248, 113, 113, 0.08); }
.dca-cell-warn { color: #F59E0B !important; background: rgba(245, 158, 11, 0.08); }

/* Right summary & how it works */
.dca-side-card {
  background: #111B2E;
  border: 1px solid #263449;
  border-radius: 12px;
  padding: 16px;
}
.dca-side-title { font-weight: 600; font-size: 0.94rem; margin-bottom: 12px; color: #F1F5F9; }
.dca-kv-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 0;
  border-bottom: 1px solid #263449;
  font-size: 0.83rem;
  color: #94A3B8;
}
.dca-kv-row strong { color: #F1F5F9; font-weight: 600; }
.dca-step-item {
  display: flex;
  gap: 10px;
  align-items: flex-start;
  margin-bottom: 12px;
  font-size: 0.79rem;
  color: #94A3B8;
}
.dca-step-item strong { color: #F1F5F9; font-size: 0.83rem; font-weight: 500; }

/* Results Summary Strip */
.dca-strip {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 12px;
  background: #111B2E;
  border: 1px solid #263449;
  border-radius: 12px;
  padding: 12px 16px;
  margin-bottom: 14px;
}
.dca-strip-item { display: flex; flex-direction: column; }
.dca-strip-label { font-size: 0.71rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 500; }
.dca-strip-val { font-size: 0.94rem; font-weight: 600; color: #F1F5F9; margin-top: 2px; }

/* Performance Summary Cards */
.dca-perf-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 12px;
}
.dca-perf-card {
  background: #111B2E;
  border: 1px solid #263449;
  border-radius: 12px;
  padding: 14px;
}
.dca-perf-winner {
  border-color: rgba(34, 197, 94, 0.7);
  background: linear-gradient(180deg, rgba(34, 197, 94, 0.08), #111B2E);
}
.dca-perf-failed { border-color: rgba(248, 113, 113, 0.55); }
.dca-perf-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.dca-rank-badge {
  display: inline-flex; align-items: center; justify-content: center;
  width: 24px; height: 24px; border-radius: 6px;
  background: #172338; border: 1px solid #263449; color: #22D3EE; font-weight: 600; font-size: 0.78rem;
}
.dca-score-pill {
  background: rgba(34, 197, 94, 0.14); color: #22C55E;
  border: 1px solid rgba(34, 197, 94, 0.38);
  padding: 2px 9px; border-radius: 999px; font-weight: 600; font-size: 0.79rem;
}
.dca-perf-name { font-weight: 600; font-size: 0.95rem; color: #F1F5F9; }
.dca-perf-prov { font-size: 0.76rem; color: #94A3B8; margin-bottom: 8px; }
.dca-best-pill {
  display: inline-block; margin-bottom: 10px;
  background: rgba(34, 197, 94, 0.14);
  border: 1px solid rgba(34, 197, 94, 0.45);
  color: #22C55E; padding: 2px 9px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
}
.dca-perf-metrics {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
  border-top: 1px solid #263449; padding-top: 8px;
}
.dca-perf-metrics span { display: block; font-size: 0.7rem; color: #64748B; }
.dca-perf-metrics strong { font-size: 0.84rem; color: #F1F5F9; font-weight: 600; }
.dca-perf-err { font-size: 0.78rem; color: #F87171; margin-top: 6px; }

/* Terminal Live Action Log */
.dca-terminal {
  background: #080D19;
  border: 1px solid #263449;
  border-radius: 10px;
  padding: 12px 14px;
  max-height: 290px;
  overflow-y: auto;
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  line-height: 1.55;
}
.dca-log-line { white-space: pre-wrap; word-break: break-word; }
.dca-log-ts { color: #64748B; }
.dca-log-src { color: #22D3EE; font-weight: 500; }
.dca-log-info .dca-log-msg { color: #94A3B8; }
.dca-log-action .dca-log-msg { color: #3B82F6; }
.dca-log-ok .dca-log-msg { color: #22C55E; }
.dca-log-warn .dca-log-msg { color: #F59E0B; }
.dca-log-err .dca-log-msg { color: #F87171; }
.dca-log-div .dca-log-msg { color: #8B5CF6; font-weight: 500; }
.dca-log-muted { color: #64748B; }

/* Cleaned dataset cards */
.dca-clean-head {
  display: flex; justify-content: space-between; align-items: center; gap: 8px;
  margin-bottom: 8px;
}
.dca-clean-name { font-weight: 600; font-size: 0.92rem; color: #F1F5F9; }
.dca-clean-sub { font-size: 0.76rem; color: #94A3B8; margin-top: 2px; }

/* Badges & Alerts */
.dca-badge {
  display: inline-block; padding: 2px 9px; border-radius: 999px;
  font-size: 0.73rem; font-weight: 500; white-space: nowrap;
}
.dca-badge-green { background: rgba(34, 197, 94, 0.14); color: #22C55E; border: 1px solid rgba(34, 197, 94, 0.4); }
.dca-badge-blue { background: rgba(245, 158, 11, 0.14); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.4); }
.dca-badge-purple { background: rgba(248, 113, 113, 0.14); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.4); }
.dca-badge-red { background: rgba(248, 113, 113, 0.14); color: #F87171; border: 1px solid rgba(248, 113, 113, 0.4); }
.dca-badge-slate { background: #172338; color: #94A3B8; border: 1px solid #263449; }

.dca-alert { padding: 10px 12px; border-radius: 10px; font-size: 0.84rem; margin: 6px 0; }
.dca-alert-error { background: rgba(248, 113, 113, 0.12); border: 1px solid rgba(248, 113, 113, 0.4); color: #F87171; }
.dca-alert-muted { background: #0D1728; border: 1px dashed #263449; color: #94A3B8; }
.dca-warning-note {
  padding: 8px 10px; border-radius: 8px; font-size: 0.8rem; margin-bottom: 8px;
  background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.35); color: #F59E0B;
}
.dca-empty-box { padding: 14px; text-align: center; color: #64748B; font-size: 0.84rem; }

/* Buttons & inputs */
button.primary, .gr-button-primary {
  background: #6366F1 !important;
  border: 1px solid #818CF8 !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
  color: #FFFFFF !important;
  transition: background 0.15s ease, transform 0.1s ease !important;
}
button.primary:hover, .gr-button-primary:hover {
  background: #4F46E5 !important;
  transform: translateY(-1px);
}

.gr-button-secondary {
  background: #172338 !important;
  border: 1px solid #263449 !important;
  color: #F1F5F9 !important;
  border-radius: 10px !important;
  font-weight: 500 !important;
}
.gr-button-secondary:hover {
  background: #1C2A40 !important;
  border-color: #6366F1 !important;
}

.gr-textbox textarea, .gr-textbox input {
  background: #0D1728 !important;
  color: #F1F5F9 !important;
  border: 1px solid #263449 !important;
  border-radius: 10px !important;
  font-family: 'Inter', -apple-system, sans-serif !important;
  font-size: 13px !important;
}
.gr-textbox textarea:focus, .gr-textbox input:focus {
  border-color: #6366F1 !important;
}

footer { display: none !important; }

@media (max-width: 900px) {
  .dca-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
"""

_key_hint = (
    "Optional — server key is configured"
    if (_SERVER_GROQ_KEY or _SERVER_OAI_KEY)
    else "Required for LLM agents — get a free Groq key at console.groq.com"
)


# ═════════════════════════════════════════════════════════════════════════════
# Gradio Blocks UI
# ═════════════════════════════════════════════════════════════════════════════

with gr.Blocks(css=CSS, title="Data Cleaning Agent Arena") as gradio_app:

    dataset_state = gr.State(value=None)

    with gr.Row(equal_height=False):
        # ── Left Navigation Sidebar ───────────────────────────────────────────
        with gr.Column(scale=1, min_width=210, elem_classes=["dca-sidebar"]):
            gr.HTML("""
            <div class="dca-brand">
              <div class="dca-brand-icon">🧹</div>
              <div>
                <div class="dca-brand-name">Data Cleaning<br/>Agent Arena</div>
                <div class="dca-brand-sub">LLM Benchmark</div>
              </div>
            </div>
            """)
            nav_arena_btn = gr.Button("⚔️  Arena", elem_classes=["dca-nav-btn", "dca-nav-active"])
            nav_results_btn = gr.Button("📊  Results", elem_classes=["dca-nav-btn"])
            nav_about_btn = gr.Button("📖  Documentation", elem_classes=["dca-nav-btn"])
            gr.HTML("""
            <div class="dca-sidebar-footer">
              <strong>AI Benchmark</strong><br/>
              Data Cleaning · LLMs · Agents
            </div>
            """)

        # ── Main Content Area ─────────────────────────────────────────────────
        with gr.Column(scale=5):

            # ══ VIEW 1: ARENA & DATASET CONFIGURATION (Image 1) ═══════════════
            with gr.Column(visible=True) as arena_view:
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.HTML("""
                        <div class="dca-page-head" style="margin-bottom:4px">
                          <div>
                            <h1 class="dca-h1">Data Cleaning Agent <span class="dca-h1-accent">Arena</span></h1>
                            <div class="dca-sub">AI models compete to clean dirty datasets — evaluate, compare and find the best data cleaning agent.</div>
                          </div>
                        </div>
                        """)
                    with gr.Column(scale=1, min_width=150):
                        arena_status_pill = gr.HTML(_render_status_pill("ready", "Arena Ready"))

                with gr.Row(equal_height=False):
                    # Left/Center Configuration Cards
                    with gr.Column(scale=3):
                        with gr.Group():
                            gr.HTML("""
                            <div class="dca-step-head">
                              <span class="dca-step-num">1</span>
                              <div>
                                <div class="dca-step-title">Select Dataset</div>
                                <div class="dca-step-sub">Choose a sample dataset or upload your own CSV file.</div>
                              </div>
                            </div>
                            """)
                            dataset_radio = gr.Radio(
                                choices=list(DATASET_CHOICE_MAP.keys()),
                                value=list(DATASET_CHOICE_MAP.keys())[0],
                                show_label=False,
                                elem_classes=["dca-card-radio"],
                            )
                            with gr.Group(visible=False) as upload_box:
                                custom_file = gr.File(
                                    label="Upload CSV (Easy ≤100 rows · Medium 101–350 · Hard >350)",
                                    file_types=[".csv"],
                                    type="filepath",
                                )
                                clear_upload_btn = gr.Button("Remove Uploaded File", size="sm")

                            dataset_preview_header = gr.HTML(_render_dataset_preview_header(None))
                            dataset_preview_table = gr.HTML("")
                            download_orig_btn = gr.DownloadButton("⬇️ Download CSV", visible=False, size="sm")

                        with gr.Group():
                            gr.HTML("""
                            <div class="dca-step-head">
                              <span class="dca-step-num">2</span>
                              <div>
                                <div class="dca-step-title">Select Models / Agents</div>
                                <div class="dca-step-sub">Choose one or more agents to run in the arena.</div>
                              </div>
                            </div>
                            """)
                            model_checkboxes = gr.CheckboxGroup(
                                choices=MODEL_NAMES,
                                value=["⚙️ Deterministic Baseline", "🤖 GPT-OSS 20B (Groq – fast)"],
                                show_label=False,
                                elem_classes=["dca-card-checks"],
                            )
                            api_key_input = gr.Textbox(
                                label=f"API Key ({_key_hint})",
                                placeholder="sk-... or gsk-... (leave blank if server key is configured)",
                                type="password",
                                lines=1,
                            )
                            run_btn = gr.Button("🚀  Start Arena", variant="primary", size="lg")

                    # Right Sidebar: Arena Summary & How It Works
                    with gr.Column(scale=1, min_width=240):
                        arena_summary_html = gr.HTML(_render_arena_summary_html(None, MODEL_NAMES[:2]))

            # ══ VIEW 2: ARENA RESULTS & CLEANED DATASETS (Image 2) ════════════
            with gr.Column(visible=False) as results_view:
                with gr.Row():
                    with gr.Column(scale=4):
                        gr.HTML("""
                        <div class="dca-page-head" style="margin-bottom:4px">
                          <div>
                            <h1 class="dca-h1">🏆 Arena Results</h1>
                            <div class="dca-sub">Performance comparison of AI agents and cleaned dataset outputs</div>
                          </div>
                        </div>
                        """)
                    with gr.Column(scale=1, min_width=150):
                        results_status_pill = gr.HTML(_render_status_pill("ready", "Idle"))

                results_summary_strip = gr.HTML(_render_results_summary_strip(None, {}, 0.0))

                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        gr.Markdown("#### 🏆 Performance Summary")
                        perf_summary_html = gr.HTML(_render_performance_summary_html({}))
                    with gr.Column(scale=2):
                        gr.Markdown("#### 📊 Agent Comparison")
                        chart = gr.Plot()

                with gr.Accordion("📡 Live Action Log", open=True):
                    log_box = gr.HTML(_render_log_terminal_html([]))

                gr.Markdown("#### 🧼 Cleaned Dataset Results")
                gr.Markdown(
                    "<span style='color:#94a3b8;font-size:0.84rem'>"
                    "Preview and download the original dataset and each agent's cleaned output independently."
                    "</span>"
                )
                cleaned_card_outputs: list = []
                with gr.Row():
                    # Card 0: Original Dataset
                    with gr.Column(visible=False, min_width=280) as orig_card_col:
                        orig_card_head = gr.HTML("")
                        orig_card_table = gr.HTML("")
                        orig_card_dl = gr.DownloadButton("⬇️ Download Original CSV", visible=False, size="sm")
                        cleaned_card_outputs.extend([orig_card_col, orig_card_head, orig_card_table, orig_card_dl])

                    # Cards 1..N: Each Agent
                    for m_name in MODEL_NAMES:
                        with gr.Column(visible=False, min_width=280) as m_col:
                            m_head = gr.HTML("")
                            m_table = gr.HTML("")
                            m_dl = gr.DownloadButton(
                                f"⬇️ Download {MODELS[m_name]['clean_filename']}",
                                visible=False,
                                size="sm",
                            )
                            cleaned_card_outputs.extend([m_col, m_head, m_table, m_dl])

            # ══ VIEW 3: DOCUMENTATION ═════════════════════════════════════════
            with gr.Column(visible=False) as about_view:
                gr.HTML("""
                <div class="dca-page-head">
                  <div>
                    <h1 class="dca-h1">📖 Documentation</h1>
                    <div class="dca-sub">Evaluation metrics, action space, and custom CSV classification rules</div>
                  </div>
                </div>
                """)
                gr.Markdown("""
                ### Evaluation Formula
                - **Row Integrity (20%)**: Penalizes duplicate rows or unintended row loss.
                - **Null Handling (20%)**: Penalizes remaining missing values (`NaN` / `None`).
                - **Cell Accuracy / Formatting (60%)**: Exact cell match against clean ground truth for Sample datasets, or whitespace/formatting cleanliness for Custom CSVs.
                - **Step Reward**: `curr_score - prev_score` (plus up to `+0.10` efficiency bonus for finishing early with score `>= 0.95`).

                ### Custom CSV Auto-Classification
                - **Easy**: `<= 100` rows (15 max steps)
                - **Medium**: `101 – 350` rows (30 max steps)
                - **Hard**: `> 350` rows (60 max steps)
                - All rows in your uploaded CSV are preserved as-is without modification.
                """)

    # ── Event wiring ──────────────────────────────────────────────────────────
    nav_outputs = [arena_view, results_view, about_view, nav_arena_btn, nav_results_btn, nav_about_btn]
    nav_arena_btn.click(lambda: on_nav_switch("arena"), outputs=nav_outputs)
    nav_results_btn.click(lambda: on_nav_switch("results"), outputs=nav_outputs)
    nav_about_btn.click(lambda: on_nav_switch("about"), outputs=nav_outputs)

    dataset_radio.change(
        on_dataset_change,
        inputs=[dataset_radio, custom_file, model_checkboxes],
        outputs=[
            dataset_state,
            upload_box,
            dataset_preview_header,
            dataset_preview_table,
            download_orig_btn,
            arena_summary_html,
        ],
    )

    custom_file.change(
        on_dataset_change,
        inputs=[dataset_radio, custom_file, model_checkboxes],
        outputs=[
            dataset_state,
            upload_box,
            dataset_preview_header,
            dataset_preview_table,
            download_orig_btn,
            arena_summary_html,
        ],
    )

    clear_upload_btn.click(on_clear_upload, outputs=[custom_file])

    model_checkboxes.change(
        on_models_change,
        inputs=[dataset_state, model_checkboxes],
        outputs=[arena_summary_html],
    )

    gradio_app.load(
        on_dataset_change,
        inputs=[dataset_radio, custom_file, model_checkboxes],
        outputs=[
            dataset_state,
            upload_box,
            dataset_preview_header,
            dataset_preview_table,
            download_orig_btn,
            arena_summary_html,
        ],
    )

    run_btn.click(
        run_arena,
        inputs=[dataset_state, dataset_radio, api_key_input, model_checkboxes],
        outputs=[
            arena_view,
            results_view,
            about_view,
            nav_arena_btn,
            nav_results_btn,
            nav_about_btn,
            run_btn,
            arena_status_pill,
            results_status_pill,
            results_summary_strip,
            perf_summary_html,
            chart,
            log_box,
            *cleaned_card_outputs,
        ],
    )


# ═════════════════════════════════════════════════════════════════════════════
# Standalone local entry point (python demo.py)
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("🧹 Data Cleaning Agent Arena  —  local development mode")
    print("UI  ->  http://localhost:7861")
    gradio_app.launch(
        server_port=7861,
        server_name="0.0.0.0",
        share=False,
        show_error=True,
    )
