"""Utilities for detecting REM/SEM EOG events from EDF data."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from sleep_stage.modules.iofiles import edf as edf_io


DEFAULT_REM_CONFIDENCE = 0.6
DEFAULT_EOG_CONFIG: Dict[str, object] = {
    'fs': 50.0,
    'allow_missing_channels': True,
    'detection': {
        'window_sec': 2.0,
        'step_sec': 0.25,
        'mirror_threshold': 0.65,
        'neg_corr_min': 0.5,
        'amp_ratio_range': (0.5, 2.0),
        'shape_similarity_min': 0.6,
        'min_duration_sec': 0.5,
        'merge_gap_sec': 1.0,
        'max_duration_sec': 25.0,
    },
    'postprocess': {
        'min_amplitude_uv': 5e-5,
        'max_amplitude_uv': 1.5e-4,
    },
    'peak_detection': {
        'prominence_multiplier': 0.8,
        'min_peak_distance_samples': 80,
    },
    'sem_classification': {
        'min_extrema': 5,
        'interval_tolerance': 0.5,
        'amplitude_tolerance': 0.5,
        'min_interval_sec': 0.2,
        'sem_padding_sec': 1.0,
    },
}

STANDARD_CHANNEL_MAP = {
    'F3-M2': 'F3_2',
    'F4-M1': 'F4_1',
    'C3-M2': 'C3_2',
    'C4-M1': 'C4_1',
    'O1-M2': 'O1_2',
    'O2-M1': 'O2_1',
    'LOC': 'LOC',
    'ROC': 'ROC',
    'EMG': 'CHIN',
    'CHIN': 'CHIN',
}


@dataclass
class EOGEvent:
    start_idx: int
    end_idx: int
    duration_sec: float
    event_type: str
    mean_score: float
    max_score: float
    max_amplitude_mv: float
    sem_details: Optional[Dict[str, object]] = None


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _normalize_channel_name(name: str) -> str:
    return name.upper().replace('-', '_').replace(' ', '')


def _extract_eog_channels(channel_map: Dict[str, np.ndarray]) -> Tuple[np.ndarray | None, np.ndarray | None]:
    loc_signal = None
    roc_signal = None
    loc_keywords = ("LOC", "EOG_L", "LEOG", "LEFT")
    roc_keywords = ("ROC", "EOG_R", "REOG", "RIGHT")

    for name, signal in channel_map.items():
        norm = _normalize_channel_name(name)
        if loc_signal is None and any(key in norm for key in loc_keywords):
            loc_signal = signal
        if roc_signal is None and any(key in norm for key in roc_keywords):
            roc_signal = signal
    if loc_signal is None:
        eog_candidates = [sig for key, sig in channel_map.items() if 'EOG' in key.upper()]
        if eog_candidates:
            loc_signal = eog_candidates[0]
    if roc_signal is None:
        eog_candidates = [
            sig
            for key, sig in channel_map.items()
            if 'EOG' in key.upper() and sig is not loc_signal
        ]
        if eog_candidates:
            roc_signal = eog_candidates[0]
    return loc_signal, roc_signal


def _smooth_signal(signal: np.ndarray, fs: float, smoothing_sec: float) -> np.ndarray:
    if smoothing_sec <= 0:
        return signal
    sigma = max(int(smoothing_sec * fs) / 3.0, 1e-3)
    return ndimage.gaussian_filter1d(signal, sigma=sigma, mode='reflect')


def _calculate_mirror_score(loc: np.ndarray, roc: np.ndarray) -> Dict[str, float]:
    eps = 1e-6
    loc_std = np.std(loc)
    roc_std = np.std(roc)
    if loc_std < eps or roc_std < eps:
        return {
            'corr': 0.0,
            'neg_corr': 0.0,
            'amp_ratio': 0.0,
            'shape_similarity': 0.0,
            'mirror_score': 0.0,
        }
    loc_norm = (loc - np.mean(loc)) / loc_std
    roc_norm = (roc - np.mean(roc)) / roc_std
    corr = np.corrcoef(loc_norm, roc_norm)[0, 1]
    if np.isnan(corr):
        corr = 0.0
    neg_corr = max(0.0, -corr)
    amp_ratio = max(loc_std, roc_std) / (min(loc_std, roc_std) + eps)
    amp_similarity = 1.0 / amp_ratio if amp_ratio > 0 else 0.0
    roc_inverted = -roc_norm
    shape_diff = np.mean((loc_norm - roc_inverted) ** 2)
    shape_similarity = 1.0 / (1.0 + shape_diff)
    mirror_score = 0.5 * neg_corr + 0.3 * shape_similarity + 0.2 * amp_similarity
    return {
        'corr': float(corr),
        'neg_corr': float(neg_corr),
        'amp_ratio': float(amp_ratio),
        'shape_similarity': float(shape_similarity),
        'mirror_score': float(mirror_score),
    }


def _detect_mirror_events(
    loc_signal: np.ndarray,
    roc_signal: np.ndarray,
    fs: float,
    params: Dict[str, object],
    allowed_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    window_samples = int(float(params['window_sec']) * fs)
    step_samples = max(1, int(float(params['step_sec']) * fs))
    mirror_threshold = float(params['mirror_threshold'])
    neg_corr_min = float(params['neg_corr_min'])
    amp_min, amp_max = params['amp_ratio_range']
    shape_similarity_min = float(params.get('shape_similarity_min', 0.6))

    length = min(len(loc_signal), len(roc_signal))
    mask = None
    if allowed_mask is not None and allowed_mask.size:
        mask = np.zeros(length, dtype=bool)
        mask[: min(length, allowed_mask.size)] = allowed_mask[: min(length, allowed_mask.size)]

    mirror_scores = np.zeros(length, dtype=float)
    score_counts = np.zeros(length, dtype=float)

    for start in range(0, max(0, length - window_samples + 1), step_samples):
        end = start + window_samples
        if end > length:
            break
        if mask is not None and not mask[start:end].any():
            continue
        feats = _calculate_mirror_score(loc_signal[start:end], roc_signal[start:end])
        valid = (
            feats['neg_corr'] >= neg_corr_min
            and amp_min <= feats['amp_ratio'] <= amp_max
            and feats['shape_similarity'] >= shape_similarity_min
        )
        if valid:
            mirror_scores[start:end] += feats['mirror_score']
            score_counts[start:end] += 1.0

    with np.errstate(divide='ignore', invalid='ignore'):
        avg_scores = np.divide(
            mirror_scores,
            score_counts,
            out=np.zeros_like(mirror_scores),
            where=score_counts > 0,
        )
    avg_scores = _smooth_signal(avg_scores, fs, 0.3)

    min_samples = int(float(params['min_duration_sec']) * fs)
    max_samples = int(float(params['max_duration_sec']) * fs)
    merge_gap = int(float(params['merge_gap_sec']) * fs)
    above_th = avg_scores >= mirror_threshold

    events: List[Dict[str, object]] = []
    idx = 0
    while idx < length:
        if not above_th[idx]:
            idx += 1
            continue
        start = idx
        while idx < length and above_th[idx]:
            idx += 1
        end = idx
        duration = end - start
        if duration < min_samples:
            continue
        if duration > max_samples:
            end = start + max_samples
        events.append(
            {
                'start_idx': start,
                'end_idx': end,
                'duration_sec': (end - start) / fs,
                'mean_score': float(np.mean(avg_scores[start:end])),
                'max_score': float(np.max(avg_scores[start:end])),
            }
        )

    if len(events) > 1:
        merged: List[Dict[str, object]] = []
        current = events[0]
        for event in events[1:]:
            gap = event['start_idx'] - current['end_idx']
            if gap <= merge_gap:
                current['end_idx'] = event['end_idx']
                current['duration_sec'] = (current['end_idx'] - current['start_idx']) / fs
                current['mean_score'] = (current['mean_score'] + event['mean_score']) / 2.0
                current['max_score'] = max(current['max_score'], event['max_score'])
            else:
                merged.append(current)
                current = event
        merged.append(current)
        events = merged

    stats: Dict[str, float] = {'window_count': float(np.count_nonzero(score_counts))}
    scoped_scores = avg_scores[mask] if mask is not None and mask.any() else avg_scores
    if scoped_scores.size:
        stats['score_mean'] = float(scoped_scores.mean())
        stats['score_std'] = float(scoped_scores.std())
        stats['score_p95'] = float(np.percentile(scoped_scores, 95))
    return events, stats


def _detect_peaks(signal: np.ndarray, fs: float, params: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:
    prominence = np.std(signal) * params.get('prominence_multiplier', 0.8)
    if prominence < 1e-6:
        prominence = np.percentile(np.abs(signal), 75)
    distance = int(params.get('min_peak_distance_samples', 20))
    peaks, _ = find_peaks(signal, prominence=prominence, distance=distance)
    troughs, _ = find_peaks(-signal, prominence=prominence, distance=distance)
    return peaks, troughs


def _check_sem_pattern(
    extrema_indices: np.ndarray,
    extrema_types: np.ndarray,
    signal: np.ndarray,
    fs: float,
    params: Dict[str, object],
) -> Optional[Dict[str, object]]:
    min_extrema = int(params['min_extrema'])
    interval_tol = float(params['interval_tolerance'])
    amp_tol = float(params['amplitude_tolerance'])
    min_interval_sec = float(params['min_interval_sec'])

    if extrema_indices.size < min_extrema:
        return None

    best: Optional[Dict[str, object]] = None
    total = extrema_indices.size
    for start in range(total - min_extrema + 1):
        current_end = start + min_extrema
        while current_end <= total:
            idx = extrema_indices[start:current_end]
            types = extrema_types[start:current_end]
            if np.any(types[1:] == types[:-1]):
                break
            intervals = np.diff(idx) / fs
            if np.any(intervals < min_interval_sec):
                break
            mean_interval = intervals.mean()
            if mean_interval <= 0:
                break
            if np.max(np.abs(intervals - mean_interval) / mean_interval) > interval_tol:
                break
            for mask in (types == 1, types == 0):
                if mask.sum() > 1:
                    vals = np.abs(signal[idx[mask]])
                    ref = vals.mean()
                    if ref == 0:
                        break
                    if np.max(np.abs(vals - ref) / ref) > amp_tol:
                        break
            else:
                candidate = {
                    'start_idx': int(idx[0]),
                    'end_idx': int(idx[-1]),
                    'num_extrema': int(len(idx)),
                    'mean_interval': float(mean_interval),
                    'interval_cv': float(np.std(intervals) / mean_interval),
                }
                if best is None or candidate['num_extrema'] > best['num_extrema']:
                    best = candidate
                current_end += 1
                continue
            break
    return best


def _detect_sem(
    loc_signal: np.ndarray,
    roc_signal: np.ndarray,
    fs: float,
    peak_params: Dict[str, object],
    sem_params: Dict[str, object],
) -> Optional[Dict[str, object]]:
    loc_peaks, loc_troughs = _detect_peaks(loc_signal, fs, peak_params)
    loc_idx = np.concatenate([loc_peaks, loc_troughs])
    loc_types = np.concatenate([
        np.ones(len(loc_peaks), dtype=int),
        np.zeros(len(loc_troughs), dtype=int),
    ])
    sorter = np.argsort(loc_idx)
    loc_sem = _check_sem_pattern(loc_idx[sorter], loc_types[sorter], loc_signal, fs, sem_params)

    roc_peaks, roc_troughs = _detect_peaks(roc_signal, fs, peak_params)
    roc_idx = np.concatenate([roc_peaks, roc_troughs])
    roc_types = np.concatenate([
        np.ones(len(roc_peaks), dtype=int),
        np.zeros(len(roc_troughs), dtype=int),
    ])
    sorter = np.argsort(roc_idx)
    roc_sem = _check_sem_pattern(roc_idx[sorter], roc_types[sorter], roc_signal, fs, sem_params)

    if loc_sem is None and roc_sem is None:
        return None
    if roc_sem is None or (loc_sem is not None and loc_sem['num_extrema'] >= roc_sem['num_extrema']):
        loc_sem = loc_sem or {}
        loc_sem['channel'] = 'LOC'
        return loc_sem
    roc_sem['channel'] = 'ROC'
    return roc_sem


def _classify_events(
    events: List[Dict[str, object]],
    loc_signal: np.ndarray,
    roc_signal: np.ndarray,
    fs: float,
    config: Dict[str, object],
) -> Tuple[List[EOGEvent], Dict[str, float]]:
    post_cfg = config['postprocess']
    peak_cfg = config['peak_detection']
    sem_cfg = config['sem_classification']
    min_amp = post_cfg['min_amplitude_uv']
    max_amp = post_cfg['max_amplitude_uv']
    padding = int(sem_cfg.get('sem_padding_sec', 1.0) * fs)

    classified: List[EOGEvent] = []
    stats = {'removed_by_amplitude': 0, 'sem_count': 0, 'rem_count': 0}

    for event in events:
        start = int(event['start_idx'])
        end = int(event['end_idx'])
        loc_seg = loc_signal[start:end]
        roc_seg = roc_signal[start:end]
        loc_amp = np.max(loc_seg) - np.min(loc_seg)
        roc_amp = np.max(roc_seg) - np.min(roc_seg)
        max_abs_amp = max(np.max(np.abs(loc_seg)), np.max(np.abs(roc_seg)))
        if max_abs_amp >= max_amp or max(loc_amp, roc_amp) < min_amp:
            stats['removed_by_amplitude'] += 1
            continue

        sem_info = _detect_sem(loc_seg, roc_seg, fs, peak_cfg, sem_cfg)
        if sem_info is not None:
            sem_start = max(start + sem_info['start_idx'] - padding, start)
            sem_end = min(start + sem_info['end_idx'] + padding, end)
            classified.append(
                EOGEvent(
                    start_idx=sem_start,
                    end_idx=sem_end,
                    duration_sec=(sem_end - sem_start) / fs,
                    event_type='SEM',
                    mean_score=event['mean_score'],
                    max_score=event['max_score'],
                    max_amplitude_mv=max_abs_amp * 1000.0,
                    sem_details=sem_info,
                )
            )
            stats['sem_count'] += 1

        rem_segments: List[Tuple[int, int]] = []
        cursor = start
        while cursor < end:
            rem_start = cursor
            rem_end = end
            if sem_info is not None:
                sem_global_start = max(start + sem_info['start_idx'] - padding, start)
                sem_global_end = min(start + sem_info['end_idx'] + padding, end)
                if cursor < sem_global_start:
                    rem_end = sem_global_start
                elif cursor < sem_global_end:
                    cursor = sem_global_end
                    continue
            if rem_end - rem_start >= int(config['detection']['min_duration_sec'] * fs):
                rem_segments.append((rem_start, rem_end))
            cursor = rem_end

        for seg_start, seg_end in rem_segments:
            classified.append(
                EOGEvent(
                    start_idx=seg_start,
                    end_idx=seg_end,
                    duration_sec=(seg_end - seg_start) / fs,
                    event_type='REM',
                    mean_score=event['mean_score'],
                    max_score=event['max_score'],
                    max_amplitude_mv=max_abs_amp * 1000.0,
                )
            )
            stats['rem_count'] += 1

    return classified, stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_eog_signals(edf_path: Path, config: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    raw, _ = edf_io.load(
        path=str(edf_path),
        preload=True,
        resample=False,
        preset='STAGENET',
        exclude=True,
        missing_ch='skip' if config.get('allow_missing_channels', True) else 'raise',
    )
    target_fs = float(config.get('fs', 50.0))
    current_fs = float(raw.info.get('sfreq', target_fs))
    if not np.isclose(current_fs, target_fs, rtol=1e-3):
        raw.resample(target_fs)
        current_fs = target_fs
    meas_date = raw.info.get('meas_date')
    if meas_date is not None:
        meas_date = meas_date.replace(tzinfo=None)
    data = raw.get_data()
    channel_map: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(raw.ch_names):
        key = STANDARD_CHANNEL_MAP.get(name, name)
        channel_map[key] = data[idx].astype(np.float32)
    raw.close()
    loc_signal, roc_signal = _extract_eog_channels(channel_map)
    if loc_signal is None or roc_signal is None:
        raise ValueError(f"LOC/ROC channels not found in {edf_path.name}")
    metadata = {'fs': current_fs, 'meas_date': meas_date, 'duration_sec': len(loc_signal) / current_fs}
    return loc_signal, roc_signal, metadata


def build_rem_sample_mask(
    sleep_preds: np.ndarray,
    sleep_probs: np.ndarray,
    stage_offset_sec: float,
    fs: float,
    total_samples: int,
    *,
    epoch_duration_sec: float = 30.0,
    rem_prob_threshold: float = DEFAULT_REM_CONFIDENCE,
) -> np.ndarray:
    mask = np.zeros(total_samples, dtype=bool)
    if sleep_probs.ndim != 2 or sleep_probs.shape[1] <= 1:
        return mask
    for idx, stage in enumerate(sleep_preds):
        if stage != 1:
            continue
        rem_prob = float(sleep_probs[idx, 1]) if idx < sleep_probs.shape[0] else 0.0
        if rem_prob < rem_prob_threshold:
            continue
        epoch_start = stage_offset_sec + idx * epoch_duration_sec
        epoch_end = epoch_start + epoch_duration_sec
        start_sample = max(int(round(epoch_start * fs)), 0)
        end_sample = min(int(round(epoch_end * fs)), total_samples)
        if start_sample >= end_sample:
            continue
        mask[start_sample:end_sample] = True
    return mask


def predict_eog_events(
    edf_path: Path,
    stage_offset_sec: float,
    sleep_preds: np.ndarray,
    sleep_probs: np.ndarray,
    *,
    config: Dict[str, object] | None = None,
    epoch_duration_sec: float = 30.0,
    rem_prob_threshold: float = DEFAULT_REM_CONFIDENCE,
) -> Tuple[List[EOGEvent], Dict[str, object], float]:
    cfg = DEFAULT_EOG_CONFIG if config is None else config
    loc_signal, roc_signal, metadata = load_eog_signals(edf_path, cfg)
    fs = float(metadata['fs'])
    total_samples = min(len(loc_signal), len(roc_signal))
    loc_signal = loc_signal[:total_samples]
    roc_signal = roc_signal[:total_samples]

    rem_mask = build_rem_sample_mask(
        np.asarray(sleep_preds, dtype=int),
        np.asarray(sleep_probs, dtype=float),
        stage_offset_sec,
        fs,
        total_samples,
        epoch_duration_sec=epoch_duration_sec,
        rem_prob_threshold=rem_prob_threshold,
    )

    mirror_events, mirror_stats = _detect_mirror_events(
        loc_signal,
        roc_signal,
        fs,
        cfg['detection'],
        allowed_mask=rem_mask,
    )
    classified_events, classify_stats = _classify_events(
        mirror_events,
        loc_signal,
        roc_signal,
        fs,
        cfg,
    )

    stats = {
        'mirror': mirror_stats,
        'classification': classify_stats,
        'total_events': len(classified_events),
    }
    return classified_events, stats, fs


def eog_events_to_intervals(events: List[EOGEvent], fs: float) -> List[Tuple[float, float]]:
    intervals: List[Tuple[float, float]] = []
    for event in events:
        start_sec = event.start_idx / fs
        end_sec = event.end_idx / fs
        intervals.append((start_sec, end_sec))
    intervals.sort()
    merged: List[Tuple[float, float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged
