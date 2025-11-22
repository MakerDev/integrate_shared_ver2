"""Utilities for detecting low chin tone events directly from EDF EMG data."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sleep_stage.modules.iofiles import edf as edf_io

DEFAULT_REM_CONFIDENCE = 0.6
DEFAULT_LCT_CONFIG: Dict[str, float | int | bool] = {
    'fs': 50.0,
    'segment_sec': 10.0,
    'rem_percentile': 85.0,
    'default_threshold_uv': 5.0,
    'min_event_sec': 10.0,
    'energy_tolerance': 0.3,
    'min_segments_above_threshold': 5,
    'rem_conf_threshold': DEFAULT_REM_CONFIDENCE,
    'energy_filter_factor': 1.5,
}


@dataclass
class LowChinEvent:
    start: float
    duration: float
    energy: float
    avg_max_amp: float
    avg_energy_density: float


STANDARD_CHANNEL_MAP = {
    'F3-': 'F3_2',
    'F4-': 'F4_1',
    'C3-': 'C3_2',
    'C4-': 'C4_1',
    'O1-': 'O1_2',
    'O2-': 'O2_1',
    'LOC': 'LOC',
    'ROC': 'ROC',
    'EMG': 'CHIN',
    'CHIN': 'CHIN',
}


def load_emg_signal(edf_path: Path, *, fs: float) -> Tuple[np.ndarray, Dict[str, float]]:
    raw, _ = edf_io.load(
        path=str(edf_path),
        preload=True,
        resample=False,
        preset='STAGENET',
        exclude=True,
        missing_ch='raise',
    )
    current_fs = float(raw.info.get('sfreq', fs))
    if not np.isclose(current_fs, fs, rtol=1e-3):
        raw.resample(fs)
        current_fs = fs
    meas_date = raw.info.get('meas_date')
    if meas_date is not None:
        meas_date = meas_date.replace(tzinfo=None)
    data = raw.get_data()
    emg_signal = None
    for idx, name in enumerate(raw.ch_names):
        key = STANDARD_CHANNEL_MAP.get(name, name)
        if 'CHIN' in key.upper():
            emg_signal = data[idx].astype(np.float32)
            break
    raw.close()
    if emg_signal is None:
        raise ValueError(f"EMG/CHIN channel not found in {edf_path.name}")
    return emg_signal * 1000.0, {'fs': current_fs, 'meas_date': meas_date}


def _segment_metrics(signal: np.ndarray, segment_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    total = (signal.size // segment_samples) * segment_samples
    trimmed = signal[:total]
    if trimmed.size == 0:
        return np.array([]), np.array([])
    segments = trimmed.reshape(-1, segment_samples)
    max_amp = np.max(np.abs(segments), axis=1)
    energy = np.sum(segments ** 2, axis=1) / (segment_samples + 1e-6)
    return max_amp, energy


def _merge_segments(segment_data: List[Tuple[float, bool, float]], segment_duration: float, energy_tolerance: float) -> List[Dict[str, object]]:
    merged: List[Dict[str, object]] = []
    current: Dict[str, object] | None = None

    def finalize(event: Dict[str, object] | None):
        if event is None:
            return
        amp_vals = event.get('max_amp_values', [])
        energy_vals = event.get('energy_values', [])
        event['avg_max_amp'] = float(np.mean(amp_vals)) if amp_vals else 0.0
        event['avg_energy_density'] = float(np.mean(energy_vals)) if energy_vals else 0.0
        merged.append(event)

    for idx, (max_amp, is_low, energy) in enumerate(segment_data):
        start_time = idx * segment_duration
        label = 'LOW' if is_low else 'HIGH'
        if current is None:
            current = {
                'start': start_time,
                'duration': segment_duration,
                'type': label,
                'max_amp_values': [max_amp],
                'energy_values': [energy],
            }
            continue
        same_type = current['type'] == label
        curr_energy = float(np.mean(current['energy_values'])) if current['energy_values'] else energy
        if same_type and abs(curr_energy - energy) <= energy_tolerance:
            current['duration'] += segment_duration
            current['max_amp_values'].append(max_amp)
            current['energy_values'].append(energy)
        else:
            finalize(current)
            current = {
                'start': start_time,
                'duration': segment_duration,
                'type': label,
                'max_amp_values': [max_amp],
                'energy_values': [energy],
            }
    finalize(current)
    return merged


def _event_energy(signal: np.ndarray, fs: float, start_sec: float, duration_sec: float) -> float:
    start_idx = int(round(start_sec * fs))
    end_idx = int(round((start_sec + duration_sec) * fs))
    start_idx = max(0, start_idx)
    end_idx = min(signal.size, end_idx)
    if end_idx <= start_idx:
        return 0.0
    segment = signal[start_idx:end_idx]
    return float(np.sum(segment ** 2) / (segment.size + 1e-6))


def _build_segment_mask(
    num_segments: int,
    segment_sec: float,
    stage_offset_sec: float,
    epoch_duration_sec: float,
    preds: np.ndarray,
    probs: np.ndarray,
    rem_prob_threshold: float,
) -> np.ndarray:
    mask = np.zeros(num_segments, dtype=bool)
    if probs.ndim != 2 or probs.shape[1] <= 1:
        return mask
    for seg_idx in range(num_segments):
        seg_mid = (seg_idx + 0.5) * segment_sec
        epoch_idx = int((seg_mid - stage_offset_sec) // epoch_duration_sec)
        if epoch_idx < 0 or epoch_idx >= preds.size:
            continue
        if preds[epoch_idx] != 1:
            continue
        rem_prob = float(probs[epoch_idx, 1])
        if rem_prob >= rem_prob_threshold:
            mask[seg_idx] = True
    return mask


def predict_low_chin_events(
    edf_path: Path,
    stage_offset_sec: float,
    sleep_preds: np.ndarray,
    sleep_probs: np.ndarray,
    *,
    config: Dict[str, object] | None = None,
    epoch_duration_sec: float = 30.0,
) -> Tuple[List[LowChinEvent], Dict[str, object], float]:
    cfg = DEFAULT_LCT_CONFIG if config is None else config
    fs = float(cfg['fs'])
    segment_sec = float(cfg['segment_sec'])
    segment_samples = int(segment_sec * fs)
    if segment_samples <= 0:
        raise ValueError('segment_sec must produce at least one sample.')
    min_event_sec = float(cfg.get('min_event_sec', DEFAULT_LCT_CONFIG['min_event_sec']))
    energy_filter_factor = float(cfg.get('energy_filter_factor', DEFAULT_LCT_CONFIG['energy_filter_factor']))

    emg_signal, metadata = load_emg_signal(edf_path, fs=fs)
    max_amp_values, segment_energy_values = _segment_metrics(emg_signal, segment_samples)
    num_segments = max_amp_values.size
    if num_segments == 0:
        return [], {'threshold_uv': cfg['default_threshold_uv'], 'segments': 0}, fs

    rem_mask = _build_segment_mask(
        num_segments,
        segment_sec,
        stage_offset_sec,
        epoch_duration_sec,
        np.asarray(sleep_preds, dtype=int),
        np.asarray(sleep_probs, dtype=float),
        float(cfg['rem_conf_threshold']),
    )
    rem_values = max_amp_values[rem_mask]
    if rem_values.size:
        threshold = float(np.percentile(rem_values, float(cfg['rem_percentile'])))
        note = ''
    else:
        threshold = float(cfg['default_threshold_uv'])
        note = 'default'

    n_over_threshold = int(np.sum(max_amp_values > threshold))
    min_over = int(cfg.get('min_segments_above_threshold', 5))
    segment_data: List[Tuple[float, bool, float]] = []
    low_segment_count = 0
    for max_amp, energy in zip(max_amp_values, segment_energy_values):
        is_low = bool(max_amp <= threshold or n_over_threshold < min_over)
        if is_low:
            low_segment_count += 1
        segment_data.append((float(max_amp), is_low, float(energy)))

    merged_events = _merge_segments(segment_data, segment_sec, float(cfg['energy_tolerance']))
    low_events_raw = [event for event in merged_events if event['type'] == 'LOW']
    high_events_raw = [event for event in merged_events if event['type'] == 'HIGH']

    enriched_low_events: List[Dict[str, object]] = []
    for event in low_events_raw:
        energy = _event_energy(emg_signal, fs, event['start'], event['duration'])
        enriched_low_events.append(
            {
                'start': float(event['start']),
                'duration': float(event['duration']),
                'energy': float(energy),
                'avg_max_amp': float(event['avg_max_amp']),
                'avg_energy_density': float(event['avg_energy_density']),
            }
        )

    energy_values = np.array([evt['energy'] for evt in enriched_low_events], dtype=float)
    energy_filter_median = float(np.median(energy_values)) if energy_values.size else None
    energy_filter_threshold = None
    filtered_low_events = enriched_low_events
    if energy_values.size and np.isfinite(energy_filter_factor) and energy_filter_factor > 0:
        energy_filter_threshold = energy_filter_median * energy_filter_factor
        filtered_low_events = [evt for evt in enriched_low_events if evt['energy'] <= energy_filter_threshold]

    low_events: List[LowChinEvent] = []
    for event in filtered_low_events:
        if event['duration'] < min_event_sec:
            continue
        low_events.append(
            LowChinEvent(
                start=event['start'],
                duration=event['duration'],
                energy=event['energy'],
                avg_max_amp=event['avg_max_amp'],
                avg_energy_density=event['avg_energy_density'],
            )
        )

    energy_stats_values = [evt.energy for evt in low_events]
    energy_mean = float(np.mean(energy_stats_values)) if energy_stats_values else None
    energy_median = float(np.median(energy_stats_values)) if energy_stats_values else None
    low_total_duration = float(sum(evt.duration for evt in low_events))
    high_total_duration = float(sum(event['duration'] for event in high_events_raw))
    low_segments_pct = float(100.0 * low_segment_count / num_segments) if num_segments else 0.0

    stats = {
        'threshold_uv': threshold,
        'segments': num_segments,
        'low_segments': low_segment_count,
        'low_segments_pct': low_segments_pct,
        'threshold_note': note,
        'low_event_count': len(low_events),
        'high_event_count': len(high_events_raw),
        'low_total_duration': low_total_duration,
        'high_total_duration': high_total_duration,
        'energy_filter_median': energy_filter_median,
        'energy_filter_threshold': energy_filter_threshold,
        'energy_mean': energy_mean,
        'energy_median': energy_median,
        'min_event_sec': min_event_sec,
    }
    return low_events, stats, fs


def low_chin_events_to_intervals(events: List[LowChinEvent]) -> List[Tuple[float, float]]:
    intervals = [(event.start, event.start + event.duration) for event in events]
    intervals.sort()
    merged: List[Tuple[float, float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged
