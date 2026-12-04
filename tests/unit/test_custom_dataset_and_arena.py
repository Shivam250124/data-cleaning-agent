"""Unit tests for custom dataset handling, intrinsic grading, and Arena v2 flows."""

from __future__ import annotations

import os
import pandas as pd
import pytest

from app.custom_dataset import (
    classify_dataset,
    export_df_to_csv_file,
    load_and_validate_csv,
)
from app.environment import DataCleaningEnv
from app.exceptions import DatasetLoadError
from app.grader import compute_intrinsic_score_breakdown
from app.models import ActionType, DifficultyLevel
import demo


def test_classify_dataset_boundaries():
    diff, steps, _, warn = classify_dataset(50)
    assert diff == DifficultyLevel.easy
    assert steps == 15
    assert warn is None

    diff, steps, _, warn = classify_dataset(200)
    assert diff == DifficultyLevel.medium
    assert steps == 30
    assert warn is None

    diff, steps, _, warn = classify_dataset(500)
    assert diff == DifficultyLevel.hard
    assert steps == 60
    assert warn is None

    diff, steps, _, warn = classify_dataset(1500)
    assert diff == DifficultyLevel.hard
    assert steps == 60
    assert warn is not None and "all rows are preserved" in warn


def test_load_and_validate_csv_success(tmp_path):
    csv_file = tmp_path / "my_data.csv"
    csv_file.write_text("id,name,age\n1, Alice ,30\n1, Alice ,30\n2,Bob,\n", encoding="utf-8")

    df, meta = load_and_validate_csv(str(csv_file))
    assert len(df) == 3  # no rows silently dropped
    assert meta.filename == "my_data.csv"
    assert meta.rows == 3
    assert meta.columns == 3
    assert meta.difficulty == DifficultyLevel.easy
    assert meta.max_steps == 15
    assert meta.is_custom is True


def test_load_and_validate_csv_rejects_invalid(tmp_path):
    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="Invalid file type"):
        load_and_validate_csv(str(bad_ext))

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="empty"):
        load_and_validate_csv(str(empty_file))

    header_only = tmp_path / "header_only.csv"
    header_only.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="no data rows"):
        load_and_validate_csv(str(header_only))


def test_export_df_to_csv_file(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    out_path = export_df_to_csv_file(df, "Deterministic Baseline Cleaned.csv", str(tmp_path))
    assert os.path.exists(out_path)
    assert os.path.basename(out_path) == "Deterministic Baseline Cleaned.csv"
    loaded = pd.read_csv(out_path)
    assert loaded.equals(df)


def test_env_reset_custom_and_intrinsic_grading():
    dirty = pd.DataFrame({
        "name": [" Alice ", " Alice ", "Bob"],
        "age": [30.0, 30.0, None],
    })
    env = DataCleaningEnv()
    obs = env.reset_custom(dirty, DifficultyLevel.easy, max_steps=15)
    assert obs.done is False
    assert obs.info.max_steps == 15

    initial_score, _, _, _ = env.get_score_breakdown()
    env.step(ActionType.drop_duplicates, {})
    env.step(ActionType.strip_whitespace, {"column": "name"})
    env.step(ActionType.fill_missing, {"column": "age", "strategy": "mean"})

    final_score, row_s, null_s, cell_s = env.get_score_breakdown()
    assert final_score > initial_score
    assert row_s == 1.0
    assert null_s == 1.0
    assert cell_s == 1.0

    cleaned_df = env.get_current_df()
    assert cleaned_df is not None
    assert len(cleaned_df) == 2
    assert cleaned_df["name"].tolist() == ["Alice", "Bob"]


def test_arena_run_retains_cleaned_csv_and_handles_failed_llm():
    diff_label = list(demo.DATASET_CHOICE_MAP.keys())[0]
    gen = demo.run_arena(
        dataset_payload=None,
        dataset_choice=diff_label,
        visitor_key="",
        model_choices=[
            "⚙️ Deterministic Baseline",
            "🤖 GPT-OSS 20B (Groq – fast)",  # no API key -> should fail cleanly
        ],
    )
    last_frame = list(gen)[-1]
    (
        _arena_v,
        _results_v,
        _about_v,
        _nav_a,
        _nav_r,
        _nav_d,
        _run_btn,
        _arena_pill,
        results_pill,
        summary_strip,
        perf_html,
        _chart_fig,
        log_html,
        *card_updates,
    ) = last_frame

    assert "Completed" in results_pill
    assert "easy_dirty.csv" in summary_strip
    assert "Deterministic Baseline" in perf_html
    assert "Best Performer" in perf_html
    assert "Failed" in perf_html
    assert "dca-terminal" in log_html

    # Card 0 = Original Dataset (4 items), Card 1 = Deterministic Baseline (4 items), Card 2 = Failed LLM (4 items)
    orig_dl = card_updates[3]
    assert orig_dl["visible"] is True
    assert os.path.exists(orig_dl["value"])

    baseline_table_html = card_updates[6]
    baseline_download = card_updates[7]
    assert "<table" in baseline_table_html
    assert baseline_download["visible"] is True
    assert os.path.exists(baseline_download["value"])

    llm_head = card_updates[9]
    llm_download = card_updates[11]
    assert "Failed" in llm_head
    assert llm_download["visible"] is False
    assert llm_download["value"] is None


def test_arena_custom_csv_flow(tmp_path):
    csv_file = tmp_path / "custom_dirty.csv"
    csv_file.write_text(
        "city,score\n Paris ,10\n Paris ,10\n London ,\n",
        encoding="utf-8",
    )
    custom_choice = "Upload CSV (Your own dataset)"
    payload, _upload_vis, preview_head, preview_table, orig_dl, _summary = demo.on_dataset_change(
        custom_choice,
        str(csv_file),
        ["⚙️ Deterministic Baseline"],
    )
    assert payload is not None
    assert "custom_dirty.csv" in preview_head
    assert "Paris" in preview_table
    assert orig_dl["visible"] is True

    gen = demo.run_arena(
        dataset_payload=payload,
        dataset_choice=custom_choice,
        visitor_key="",
        model_choices=["⚙️ Deterministic Baseline"],
    )
    last_frame = list(gen)[-1]
    _, _, _, _, _, _, _, _, results_pill, _, perf_html, _, _, *card_updates = last_frame
    assert "Completed" in results_pill
    assert "Deterministic Baseline" in perf_html
    assert card_updates[7]["visible"] is True
    assert os.path.exists(card_updates[7]["value"])
