from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Mapping

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, peak_prominences

KCOMPLEX_POSTPROCESS_VERSION = 1
DEFAULT_MARGIN_CANDIDATES = (0.5, 0.75, 1.0, 1.25, 1.5)
DEFAULT_APPROX_WINDOW_SEC = 0.35
DEFAULT_MIN_DURATION = 0.15


def build_channel_index_map(dataset) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for idx, (_sid, channel) in enumerate(getattr(dataset, "user_infos", [])):
        mapping.setdefault(channel, []).append(idx)
    return mapping


def get_raw_segment(dataset, channel: str, page_num: int, start25: int, stop25: int, *, raw_fs: int | None = None) -> np.ndarray:
    raw_fs = raw_fs or int(getattr(dataset, "fs", 200))
    dataset_fs = int(getattr(dataset, "fs", 200))
    if raw_fs != dataset_fs:
        raise ValueError("Only dataset.fs sampling rate is currently supported")

    if not hasattr(dataset, "_idx_map"):
        dataset._idx_map = build_channel_index_map(dataset)
    try:
        dataset_idx = dataset._idx_map[channel][page_num]
    except (KeyError, IndexError) as exc:
        raise IndexError(f"Channel {channel} page {page_num} missing in dataset") from exc

    raw_signals = getattr(dataset, "raw_signals", None)
    if raw_signals is None:
        raise ValueError("Dataset does not expose raw_signals; cannot refine K-complex events")

    seg = raw_signals[dataset_idx]
    stride = int(getattr(dataset, "stride", 8))
    border = int(getattr(dataset, "border_size", 0))
    raw_start = border + start25 * stride
    raw_stop = border + stop25 * stride
    raw_start = int(max(raw_start, 0))
    raw_stop = int(min(raw_stop, seg.shape[-1]))
    if raw_start >= raw_stop:
        raise ValueError("Invalid raw segment boundaries for K-complex post-process")
    return seg[raw_start:raw_stop].copy()


def _linear_zero_fraction(v0: float, v1: float) -> float:
    denom = v1 - v0
    if abs(denom) < 1e-12:
        return 0.5
    return -v0 / denom


def _find_zero_crossing(signal: np.ndarray, pivot_idx: int, direction: int) -> float | None:
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1")
    n = len(signal)
    if n == 0:
        return None
    if direction == -1:
        for idx in range(min(pivot_idx, n - 1), 0, -1):
            prev_val = signal[idx - 1]
            curr_val = signal[idx]
            if prev_val == 0:
                return float(idx - 1)
            if curr_val == 0:
                return float(idx)
            if prev_val * curr_val < 0:
                frac = float(np.clip(_linear_zero_fraction(prev_val, curr_val), 0.0, 1.0))
                return (idx - 1) + frac
    else:
        for idx in range(max(pivot_idx, 0), n - 1):
            curr_val = signal[idx]
            next_val = signal[idx + 1]
            if curr_val == 0:
                return float(idx)
            if next_val == 0:
                return float(idx + 1)
            if curr_val * next_val < 0:
                frac = float(np.clip(_linear_zero_fraction(curr_val, next_val), 0.0, 1.0))
                return idx + frac
    return None


def _approximate_zero(signal: np.ndarray, pivot_idx: int, direction: int, max_search: int) -> float:
    n = len(signal)
    if n == 0:
        return 0.0
    if direction < 0:
        start = max(0, pivot_idx - max_search)
        stop = pivot_idx + 1
    else:
        start = pivot_idx
        stop = min(n, pivot_idx + max_search + 1)
    if start >= stop:
        return float(np.clip(pivot_idx, 0, n - 1))
    window = signal[start:stop]
    rel_idx = int(np.argmin(np.abs(window)))
    return float(start + rel_idx)


def validate_kcomplex(raw_seg, fs_raw: int, min_duration: float = DEFAULT_MIN_DURATION) -> tuple[bool, dict]:
    nyquist = fs_raw / 2.0
    low = 0.5 / nyquist
    high = 4.0 / nyquist
    b, a = butter(4, [low, high], btype="band")
    filtered_sig = filtfilt(b, a, raw_seg)

    noise_level = np.std(raw_seg - filtered_sig)
    signal_level = np.std(filtered_sig)
    snr = signal_level / (noise_level + 1e-10)
    if snr < 1.5:
        return False, {"reason": "low_snr", "snr": snr}

    min_distance = int(fs_raw * 0.2)
    neg_peaks, _ = find_peaks(-filtered_sig, distance=min_distance)
    pos_peaks, _ = find_peaks(filtered_sig, distance=min_distance)
    if len(neg_peaks) == 0 or len(pos_peaks) == 0:
        return False, {"reason": "no_peak"}

    neg_prom = peak_prominences(-filtered_sig, neg_peaks)[0]
    pos_prom = peak_prominences(filtered_sig, pos_peaks)[0]
    main_pos_peak = int(pos_peaks[int(np.argmax(pos_prom))])
    following_neg = neg_peaks[neg_peaks > main_pos_peak]
    if len(following_neg) == 0:
        return False, {"reason": "no_neg_after_pos"}

    window = (following_neg - main_pos_peak) <= int(fs_raw * 1.0)
    following_neg = following_neg[window]
    if len(following_neg) == 0:
        return False, {"reason": "neg_out_of_window"}

    main_neg_peak = int(following_neg[0])
    pos_amplitudes = filtered_sig[pos_peaks]
    max_pos_amplitude = float(np.max(pos_amplitudes))
    similar_peaks = int(np.sum(pos_amplitudes >= max_pos_amplitude * 0.7))
    if similar_peaks >= 2:
        return False, {"reason": "multiple_pos", "similar_peaks": similar_peaks}

    duration = (main_neg_peak - main_pos_peak) / fs_raw
    if duration < 0.08 or duration > 0.7:
        return False, {"reason": "duration", "duration": duration}

    pos_amplitude = float(filtered_sig[main_pos_peak])
    neg_amplitude = float(abs(filtered_sig[main_neg_peak]))
    peak_to_peak = pos_amplitude + neg_amplitude

    kc_start = max(0, main_pos_peak - int(fs_raw * 0.1))
    kc_end = min(len(filtered_sig) - 1, main_neg_peak + int(fs_raw * 0.2))
    total_duration = (kc_end - kc_start) / fs_raw
    if total_duration < min_duration:
        return False, {"reason": "short_duration", "total_duration": total_duration}

    diff_signal = np.diff(filtered_sig)
    if diff_signal.size:
        max_diff = float(np.max(np.abs(diff_signal)))
        median_diff = float(np.median(np.abs(diff_signal)))
        if max_diff > median_diff * 20 or peak_to_peak > 250:
            return False, {"reason": "artifact"}

    zero_before = _find_zero_crossing(filtered_sig, main_pos_peak, -1)
    zero_after = _find_zero_crossing(filtered_sig, main_neg_peak, 1)

    features = {
        "valid": True,
        "pos_peak_pos": main_pos_peak,
        "neg_peak_pos": main_neg_peak,
        "duration": duration,
        "amplitude": peak_to_peak,
        "pos_amplitude": pos_amplitude,
        "neg_amplitude": neg_amplitude,
        "raw_peak_to_peak": peak_to_peak,
        "snr": snr,
        "total_duration": total_duration,
        "num_pos_peaks": int(len(pos_peaks)),
        "max_pos_amplitude": max_pos_amplitude,
        "all_pos_peaks": pos_peaks,
        "all_pos_amplitudes": pos_amplitudes,
        "zero_cross_before_pos": None if zero_before is None else float(zero_before),
        "zero_cross_after_neg": None if zero_after is None else float(zero_after),
        "segment_length": len(filtered_sig),
    }
    return True, features


def _find_event_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    events: list[tuple[int, int]] = []
    in_event = False
    start_idx = 0
    for idx, val in enumerate(mask):
        if val and not in_event:
            in_event = True
            start_idx = idx
        elif not val and in_event:
            events.append((start_idx, idx))
            in_event = False
    if in_event:
        events.append((start_idx, mask.size))
    return events


def _refine_event(
    start_idx: int,
    end_idx: int,
    *,
    channel: str,
    dataset,
    fs_pred: int,
    fs_raw: int,
    page_duration: float,
    page_pred_len: int,
    stride: int,
    margin_candidates: Iterable[float],
    approx_window_samples: int,
    max_index: int,
) -> tuple[tuple[int, int] | None, str | None]:
    if end_idx <= start_idx:
        end_idx = start_idx + 1
    t0 = start_idx / fs_pred
    page_idx = int(t0 // page_duration)
    offset_s = t0 - page_idx * page_duration
    raw_start = int(offset_s * fs_raw)
    raw_duration = max(1, end_idx - start_idx)
    raw_end = raw_start + int(round(raw_duration / fs_pred * fs_raw))

    if not margin_candidates:
        margin_candidates = (0.0,)
    last_margin = margin_candidates[-1]
    for margin_sec in margin_candidates:
        margin = int(round(margin_sec * fs_raw))
        raw_start_ext = max(0, raw_start - margin)
        raw_end_ext = raw_end + margin
        start25 = raw_start_ext // stride
        stop25 = max(start25 + 1, math.ceil(raw_end_ext / stride))
        try:
            raw_seg = get_raw_segment(dataset, channel, page_idx, start25, stop25, raw_fs=fs_raw)
        except Exception as exc:
            return None, f"segment_error:{exc}"

        is_valid, features = validate_kcomplex(raw_seg, fs_raw)
        if not is_valid:
            return None, features.get("reason", "invalid_waveform")

        zero_before = features.get("zero_cross_before_pos")
        zero_after = features.get("zero_cross_after_neg")
        if (zero_before is None or zero_after is None) and margin_sec < last_margin:
            continue
        if zero_before is None or zero_after is None:
            pos_peak = int(features.get("pos_peak_pos", 0))
            neg_peak = int(features.get("neg_peak_pos", len(raw_seg) - 1))
            if zero_before is None:
                zero_before = _approximate_zero(raw_seg, pos_peak, -1, approx_window_samples)
            if zero_after is None:
                zero_after = _approximate_zero(raw_seg, neg_peak, 1, approx_window_samples)
        raw_base = start25 * stride
        zero_before_raw = raw_base + float(zero_before)
        zero_after_raw = raw_base + float(zero_after)
        zero_before_pred = zero_before_raw / stride
        zero_after_pred = zero_after_raw / stride
        page_offset = page_idx * page_pred_len
        refined_start = int(np.clip(math.floor(page_offset + zero_before_pred), 0, max_index))
        refined_end = int(np.clip(math.ceil(page_offset + zero_after_pred), 0, max_index))
        if refined_end <= refined_start:
            refined_end = min(max_index, refined_start + 1)
        return (refined_start, refined_end), None
    return None, "processing_error"


def postprocess_kcomplex_events(
    preds_by_channel: Mapping[str, np.ndarray],
    dataset,
    *,
    page_duration: float | None = None,
    fs_raw: int | None = None,
    margin_candidates: Iterable[float] = DEFAULT_MARGIN_CANDIDATES,
    approx_window_sec: float = DEFAULT_APPROX_WINDOW_SEC,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, object]]]:
    if not preds_by_channel:
        return {}, {}

    fs_raw = int(fs_raw or getattr(dataset, "fs", 200))
    stride = int(getattr(dataset, "stride", 8))
    fs_pred = max(1, int(round(fs_raw / max(stride, 1))))
    page_duration = float(page_duration or getattr(dataset, "page_duration", 10))
    page_pred_len = int(round(page_duration * fs_pred))
    approx_window_samples = max(1, int(round(fs_raw * approx_window_sec)))
    margin_seq = list(margin_candidates)
    if not margin_seq:
        margin_seq = [0.0]

    refined_map: dict[str, np.ndarray] = {}
    stats: dict[str, dict[str, object]] = {}

    for channel, mask in preds_by_channel.items():
        arr = np.asarray(mask, dtype=np.uint8).copy()
        events = _find_event_segments(arr)
        refined_segments: list[tuple[int, int]] = []
        rejection_counts: Counter[str] = Counter()
        for start_idx, end_idx in events:
            (segment, reason) = _refine_event(
                start_idx,
                end_idx,
                channel=channel,
                dataset=dataset,
                fs_pred=fs_pred,
                fs_raw=fs_raw,
                page_duration=page_duration,
                page_pred_len=page_pred_len,
                stride=stride,
                margin_candidates=margin_seq,
                approx_window_samples=approx_window_samples,
                max_index=arr.size,
            )
            if segment is None:
                rejection_counts[reason or "unknown"] += 1
                continue
            seg_start, seg_end = segment
            seg_start = max(0, min(seg_start, arr.size))
            seg_end = max(seg_start + 1, min(seg_end, arr.size))
            refined_segments.append((seg_start, seg_end))

        refined_mask = np.zeros_like(arr, dtype=np.uint8)
        for seg_start, seg_end in refined_segments:
            refined_mask[seg_start:seg_end] = 1
        refined_map[channel] = refined_mask
        stats[channel] = {
            "input_events": len(events),
            "validated_events": len(refined_segments),
            "rejected_events": len(events) - len(refined_segments),
            "rejection_reasons": dict(rejection_counts),
        }

    return refined_map, stats
