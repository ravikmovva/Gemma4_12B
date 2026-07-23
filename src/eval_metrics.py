"""Quality metrics for dense video captioning (ActivityNet Captions style).

Implements temporal IoU matching and SODA_c (Fujita et al., ECCV 2020) with a lightweight
token-F1 caption scorer. Optional pycocoevalcap CIDEr is used when installed.
"""
from __future__ import annotations

import re
from typing import Sequence

Event = dict  # {event, start_time, end_time}


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Temporal intersection-over-union for two segments in seconds."""
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = min(max(a_end, b_end) - min(a_start, b_start), a_end - a_start + b_end - b_start)
    return inter / (union + 1e-8)


def _events_to_segments(events: Sequence[Event]) -> tuple[list[str], list[tuple[float, float]]]:
    texts = [str(e["event"]).strip() for e in events]
    times = [(float(e["start_time"]), float(e["end_time"])) for e in events]
    return texts, times


def _tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [t for t in text.split() if t]


def _caption_f1(ref: str, hyp: str) -> float:
    ref_t = _tokenize(ref)
    hyp_t = _tokenize(hyp)
    if not ref_t or not hyp_t:
        return 0.0
    ref_set, hyp_set = set(ref_t), set(hyp_t)
    overlap = len(ref_set & hyp_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(hyp_set)
    rec = overlap / len(ref_set)
    return 2 * prec * rec / (prec + rec)


def _caption_score_matrix(pred_sents: list[str], gold_sents: list[str]) -> list[list[float]]:
    """Pairwise caption scores: rows = gold, cols = pred."""
    return [[_caption_f1(g, p) for p in pred_sents] for g in gold_sents]


def _iou_matrix(
    pred_times: list[tuple[float, float]],
    gold_times: list[tuple[float, float]],
) -> list[list[float]]:
    return [
        [temporal_iou(p[0], p[1], g[0], g[1]) for p in pred_times]
        for g in gold_times
    ]


def _chased_dp_assignment(scores: list[list[float]]) -> tuple[float, list[tuple[int, int]]]:
    """Find the best monotonic gold↔pred event matching (SODA, Fujita et al. ECCV 2020).

    ``scores[r][c]`` is the reward for pairing gold event *r* with predicted event *c*.
    Rows and columns stay in time order; we may skip events on either side.

    ``dp[i][j]`` = max total score aligning gold[0..i] with pred[0..j]. Each cell picks
    one of three moves: skip gold *i*, skip pred *j*, or match (i, j) and add scores[i][j].
    That recurrence is sequence-alignment DP (same family as edit distance), not a continuous
    optimizer — we fill the table once and backtrace ``path`` for the chosen pairs.
    """
    if not scores or not scores[0]:
        return 0.0, []
    n_g, n_p = len(scores), len(scores[0])
    dp = [[-1.0] * n_p for _ in range(n_g)]
    path = [[0] * n_p for _ in range(n_g)]

    def transition(i: int, j: int) -> float:
        if dp[i][j] >= 0:
            return dp[i][j]
        if i == 0 and j == 0:
            state = [-1.0, -1.0, scores[i][j]]
        elif i == 0:
            state = [-1.0, transition(i, j - 1), scores[i][j]]
        elif j == 0:
            state = [transition(i - 1, j), -1.0, scores[i][j]]
        else:
            state = [
                transition(i - 1, j),
                transition(i, j - 1),
                transition(i - 1, j - 1) + scores[i][j],
            ]
        best = max(state)
        dp[i][j] = best
        path[i][j] = state.index(best)
        return best

    def get_pairs(i: int, j: int) -> list[tuple[int, int]]:
        cols = [c for c in range(j + 1) if path[i][c] == 2]
        if i != 0 and not cols:
            return get_pairs(i - 1, j)
        if i == 0 or cols[-1] == 0:
            return [(i, cols[-1])]
        return get_pairs(i - 1, cols[-1] - 1) + [(i, cols[-1])]

    max_score = transition(n_g - 1, n_p - 1)
    pairs = get_pairs(n_g - 1, n_p - 1)
    return max_score, pairs


def _soda_from_matrices(
    iou: list[list[float]],
    cap: list[list[float]],
    *,
    mode: str,
) -> dict[str, float]:
    """Compute SODA precision/recall/F1 for one video."""
    n_g, n_p = len(iou), len(iou[0]) if iou else 0
    if n_g == 0 or n_p == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matched_tiou_mean": 0.0}

    if mode == "c":
        combined = [[iou[r][c] * cap[r][c] for c in range(n_p)] for r in range(n_g)]
        max_score, pairs = _chased_dp_assignment(combined)
    elif mode == "d":
        max_score, pairs = _chased_dp_assignment(iou)
    else:
        raise ValueError(f"unsupported SODA mode: {mode}")

    p = max_score / n_p
    r = max_score / n_g
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    matched_ious = [iou[g][p_idx] for g, p_idx in pairs] if pairs else []
    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "matched_tiou_mean": sum(matched_ious) / len(matched_ious) if matched_ious else 0.0,
    }


def score_video(gold: Sequence[Event], pred: Sequence[Event]) -> dict[str, float]:
    """Score one video's predicted events against gold."""
    g_texts, g_times = _events_to_segments(gold)
    p_texts, p_times = _events_to_segments(pred)
    if not g_times or not p_times:
        return {
            "tiou_f1": 0.0,
            "tiou_mean": 0.0,
            "soda_c": 0.0,
            "soda_c_precision": 0.0,
            "soda_c_recall": 0.0,
        }

    iou = _iou_matrix(p_times, g_times)
    cap = _caption_score_matrix(p_texts, g_texts)
    soda_d = _soda_from_matrices(iou, cap, mode="d")
    soda_c = _soda_from_matrices(iou, cap, mode="c")
    return {
        "tiou_f1": soda_d["f1"],
        "tiou_mean": soda_d["matched_tiou_mean"],
        "soda_c": soda_c["f1"],
        "soda_c_precision": soda_c["precision"],
        "soda_c_recall": soda_c["recall"],
    }


def aggregate_scores(per_video: list[dict[str, float]]) -> dict[str, float]:
    """Macro-average per-video scores."""
    if not per_video:
        return {}
    keys = per_video[0].keys()
    return {k: sum(v[k] for v in per_video) / len(per_video) for k in keys}
