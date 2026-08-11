"""Deterministic window-index sampling for few-shot forecasting datasets.

The sampler works in *forecast-window start-index space*.  This is important:
it preserves the number of supervised training windows without concatenating
disconnected raw time blocks or creating invalid cross-block windows.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


SUPPORTED_STRATEGIES = ("head", "uniform_blocks")
SUPPORTED_BUDGET_MODES = ("current_windows", "exact_windows")


def _window_budget(
    train_len: int,
    seq_len: int,
    pred_len: int,
    percent: int,
    budget_mode: str,
) -> Tuple[int, int]:
    """Return ``(selected_windows, all_valid_windows)``.

    ``current_windows`` exactly preserves the sample count produced by the
    repository's previous head-truncation formula.  ``exact_windows`` selects
    the requested percentage of all valid supervised windows.
    """

    full_window_count = max(train_len - seq_len - pred_len + 1, 0)
    if percent >= 100:
        return full_window_count, full_window_count

    if budget_mode == "current_windows":
        legacy_border2 = (train_len - seq_len) * percent // 100 + seq_len
        selected = legacy_border2 - seq_len - pred_len + 1
    elif budget_mode == "exact_windows":
        selected = full_window_count * percent // 100
    else:
        raise ValueError(
            "Unsupported few-shot budget mode {!r}; choose one of {}".format(
                budget_mode,
                SUPPORTED_BUDGET_MODES,
            )
        )

    selected = min(max(selected, 0), full_window_count)
    return selected, full_window_count


def _contiguous_ranges(starts: np.ndarray) -> List[Tuple[int, int]]:
    """Convert sorted starts into inclusive contiguous ``(first, last)`` ranges."""

    if starts.size == 0:
        return []

    split_points = np.flatnonzero(np.diff(starts) > 1) + 1
    groups = np.split(starts, split_points)
    return [(int(group[0]), int(group[-1])) for group in groups]


def _merge_half_open_ranges(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge sorted half-open ranges, including directly adjacent ranges."""

    merged: List[List[int]] = []
    for start, end in sorted(ranges):
        if not merged or start > merged[-1][1]:
            merged.append([int(start), int(end)])
        else:
            merged[-1][1] = max(merged[-1][1], int(end))
    return [(start, end) for start, end in merged]


def build_train_window_starts(
    train_len: int,
    seq_len: int,
    pred_len: int,
    percent: int,
    strategy: str = "uniform_blocks",
    num_blocks: int = 4,
    budget_mode: str = "current_windows",
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Build valid deterministic training-window start indices.

    For ``uniform_blocks``, the valid start-index domain is divided into equal
    temporal bins and one centered contiguous run of starts is selected from
    each bin.  No sample can cross a raw block boundary because every returned
    start is evaluated against the original, un-concatenated training array.
    """

    if train_len <= 0:
        raise ValueError("train_len must be positive")
    if seq_len <= 0 or pred_len <= 0:
        raise ValueError("seq_len and pred_len must be positive")
    if not 0 < percent <= 100:
        raise ValueError("percent must be in the interval [1, 100]")
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            "Unsupported few-shot strategy {!r}; choose one of {}".format(
                strategy,
                SUPPORTED_STRATEGIES,
            )
        )
    if num_blocks <= 0:
        raise ValueError("fewshot_blocks must be positive")

    selected_count, full_window_count = _window_budget(
        train_len=train_len,
        seq_len=seq_len,
        pred_len=pred_len,
        percent=percent,
        budget_mode=budget_mode,
    )

    # Full-data training should remain full-data training, regardless of the
    # few-shot strategy default.
    if percent >= 100 or strategy == "head":
        starts = np.arange(selected_count, dtype=np.int64)
    elif selected_count == 0:
        starts = np.empty(0, dtype=np.int64)
    else:
        active_blocks = min(num_blocks, selected_count)
        bin_edges = np.linspace(
            0,
            full_window_count,
            active_blocks + 1,
            dtype=np.int64,
        )
        base_count, remainder = divmod(selected_count, active_blocks)
        selected_groups = []

        for block_id in range(active_blocks):
            block_count = base_count + (1 if block_id < remainder else 0)
            bin_left = int(bin_edges[block_id])
            bin_right = int(bin_edges[block_id + 1])
            bin_width = bin_right - bin_left
            if block_count > bin_width:
                raise ValueError(
                    "Cannot place {} starts in block {} with width {}. "
                    "Reduce fewshot_blocks or the requested percentage.".format(
                        block_count,
                        block_id,
                        bin_width,
                    )
                )

            block_left = bin_left + (bin_width - block_count) // 2
            selected_groups.append(
                np.arange(block_left, block_left + block_count, dtype=np.int64)
            )

        starts = np.concatenate(selected_groups)

    if starts.size:
        if int(starts[0]) < 0:
            raise AssertionError("Generated a negative training-window start")
        if int(starts[-1]) + seq_len + pred_len > train_len:
            raise AssertionError("Generated a training window outside the official train split")
    if starts.size != selected_count:
        raise AssertionError(
            "Generated {} starts, expected {}".format(starts.size, selected_count)
        )
    if np.unique(starts).size != starts.size:
        raise AssertionError("Generated duplicate training-window starts")

    start_ranges = _contiguous_ranges(starts)
    raw_ranges = _merge_half_open_ranges(
        [
            (first, last + seq_len + pred_len)
            for first, last in start_ranges
        ]
    )
    visible_raw_count = sum(end - start for start, end in raw_ranges)

    metadata: Dict[str, object] = {
        "strategy": strategy,
        "percent": int(percent),
        "budget_mode": budget_mode,
        "requested_blocks": int(num_blocks),
        "actual_blocks": len(start_ranges),
        "window_count": int(starts.size),
        "full_window_count": int(full_window_count),
        "window_ratio": (
            float(starts.size) / full_window_count if full_window_count else 0.0
        ),
        "start_ranges": start_ranges,
        "raw_ranges": raw_ranges,
        "visible_raw_count": int(visible_raw_count),
        "visible_raw_ratio": float(visible_raw_count) / train_len,
    }
    return starts, metadata


def sequential_window_starts(data_len: int, seq_len: int, pred_len: int) -> np.ndarray:
    """Return every valid local start for validation/test data arrays."""

    count = max(data_len - seq_len - pred_len + 1, 0)
    return np.arange(count, dtype=np.int64)


def format_sampling_summary(
    metadata: Dict[str, object],
    dates: Optional[Sequence[object]] = None,
) -> str:
    """Create a compact auditable summary for logs and remote experiments."""

    parts = [
        "Few-shot sampling: strategy={strategy} budget={budget_mode} "
        "windows={window_count}/{full_window_count} ({window_ratio:.4%}) "
        "blocks={actual_blocks} visible_raw={visible_raw_count} "
        "({visible_raw_ratio:.4%})".format(**metadata)
    ]

    raw_ranges = metadata.get("raw_ranges", [])
    for block_id, (start, end) in enumerate(raw_ranges, start=1):
        block_text = "block{}=[{}, {})".format(block_id, start, end)
        if dates is not None and end > start:
            block_text += " dates={} -> {}".format(dates[start], dates[end - 1])
        parts.append(block_text)
    return " | ".join(parts)

