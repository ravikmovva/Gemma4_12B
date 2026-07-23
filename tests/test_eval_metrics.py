"""Unit tests for eval_metrics (tIoU / SODA_c)."""
from __future__ import annotations

import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from eval_metrics import score_video, temporal_iou, aggregate_scores  # noqa: E402


def test_temporal_iou_identical():
    assert temporal_iou(0.0, 10.0, 0.0, 10.0) == pytest.approx(1.0)


def test_temporal_iou_disjoint():
    assert temporal_iou(0.0, 5.0, 10.0, 15.0) == 0.0


def test_score_video_perfect_match():
    gold = [{"event": "a dog runs across the yard", "start_time": 0.0, "end_time": 10.0}]
    pred = [{"event": "a dog runs across the yard", "start_time": 0.0, "end_time": 10.0}]
    s = score_video(gold, pred)
    assert s["tiou_mean"] == pytest.approx(1.0)
    assert s["soda_c"] > 0.9


def test_score_video_empty_pred():
    gold = [{"event": "something happens", "start_time": 0.0, "end_time": 5.0}]
    s = score_video(gold, [])
    assert s["tiou_f1"] == 0.0
    assert s["soda_c"] == 0.0


def test_aggregate_scores():
    rows = [
        {"tiou_mean": 0.5, "tiou_f1": 0.4, "soda_c": 0.3},
        {"tiou_mean": 0.7, "tiou_f1": 0.6, "soda_c": 0.5},
    ]
    agg = aggregate_scores(rows)
    assert agg["tiou_mean"] == 0.6
    assert agg["soda_c"] == 0.4
