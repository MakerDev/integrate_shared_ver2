import argparse
import contextlib
import copy
import io
import math
import pickle
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import sys
from sklearn.metrics import confusion_matrix, f1_score

from int_sleep_score_comb import (
    pred_arousal,
    pred_sleep_stage,
    pred_micro_event,
    EPOCH_DURATION_SEC,
    MICRO_EVENT_FS,
)
from micro_event.util.tools import load_arousal_xml as load_arousal_annotations
from micro_event.util_detect_eog import (
    DEFAULT_EOG_CONFIG,
    EOGEvent,
    eog_events_to_intervals,
    predict_eog_events,
)
from micro_event.util_detect_lct import (
    DEFAULT_LCT_CONFIG,
    LowChinEvent,
    low_chin_events_to_intervals,
    predict_low_chin_events,
)
from micro_event.util_postprocess_kcomp import (
    KCOMPLEX_POSTPROCESS_VERSION,
    postprocess_kcomplex_events,
)
from tools.utils import load_sleep_stage
from sleep_stage.modules.iofiles import edf as edf_io
from sleep_stage.utils.post_process import run_postprocess


STAGE_ID_TO_NAME = {
    0: "W",
    1: "R",
    2: "N1",
    3: "N2",
    4: "N3",
}
XML_TIMESTAMP_FMT = "%Y-%m-%dT%H:%M:%S.%f"
HALF_EPOCH_SEC = EPOCH_DURATION_SEC / 2.0
SCRIPT_DIR = Path(__file__).resolve().parent
RULE_NAMES = {
    3: "post_arousal_n2_downgrade",
    4: "front_arousal_n2_to_n1",
    7: "high_conf_singleton_alignment",
    11: "rem_low_confidence_bridge",
    12: "arousal_prev_no_micro_n1_restore",
    13: "eog_rem_force",
}
MICRO_EVENT_STAGE_THRESHOLD = {
    "spindle": 0.2,
    "kcomplex": 0.2,
}
POST_AROUSAL_RULE = 3
FRONT_AROUSAL_RULE = 4
HIGH_CONF_SINGLETON_RULE = 7
REM_LOW_CONFIDENCE_BRIDGE_RULE = 11
AROUSAL_PREV_NO_MICRO_RULE = 12
EOG_REM_FORCE_RULE = 13
N2_CONFIDENCE_THRESHOLD = 0.92
N1_CONFIDENCE_THRESHOLD = 0.85
HIGH_CONF_NEIGHBOR_THRESHOLD = 0.85
RULE_CONFIDENCE_LOCK = 0.90
RULE_PREVENTION_THRESHOLD = 0.15 # 룰을 적용한 stage의 신뢰도가 이 이하로 떨어지면 룰 적용을 취소
EOG_DETECTION_CONFIG = copy.deepcopy(DEFAULT_EOG_CONFIG)
LCT_DETECTION_CONFIG = copy.deepcopy(DEFAULT_LCT_CONFIG)
CACHE_VERSION = 1
RULE_APPLICATION_SEQUENCE = [
    REM_LOW_CONFIDENCE_BRIDGE_RULE,
    FRONT_AROUSAL_RULE,
    POST_AROUSAL_RULE,
    AROUSAL_PREV_NO_MICRO_RULE,
    HIGH_CONF_SINGLETON_RULE,
    EOG_REM_FORCE_RULE,
]
RULE_PRIORITY_MAP = {rule_no: idx for idx, rule_no in enumerate(RULE_APPLICATION_SEQUENCE)}
AROUSAL_RULES = {FRONT_AROUSAL_RULE, POST_AROUSAL_RULE, AROUSAL_PREV_NO_MICRO_RULE}
AROUSAL_PRIORITY_THRESHOLD = max(RULE_PRIORITY_MAP[rule_no] for rule_no in AROUSAL_RULES)


class StdoutTee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            if hasattr(stream, "flush"):
                stream.flush()


def prediction_cache_path(output_dir: Path, edf_path: Path) -> Path:
    return output_dir / f"{edf_path.stem}_PREPRED.pkl"


def serialize_datetime(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.isoformat()


def deserialize_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value)


def clone_micro_event_map(events) -> dict[str, dict[str, np.ndarray]]:
    if not isinstance(events, dict):
        return {}
    cloned: dict[str, dict[str, np.ndarray]] = {}
    for event_type, channel_map in events.items():
        if not isinstance(channel_map, dict):
            continue
        cloned[event_type] = {
            str(channel): np.asarray(arr, dtype=int).copy()
            for channel, arr in channel_map.items()
        }
    return cloned


def load_prediction_cache(path: Path) -> dict | None:
    with open(path, "rb") as fp:
        return pickle.load(fp)


def save_prediction_cache(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fp:
        pickle.dump(payload, fp)


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Run integrated sleep scoring with association rules across EDF files and export combined XML reports.",
    )
    parser.add_argument(
        "--edf-dir",
        type=Path,
        default=Path("/home/honeynaps/data/GOLDEN/EDF2"),
        # default=Path("/home/honeynaps/data/250718_CND/EDF"),
        help="Directory containing EDF files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/honeynaps/data/shared/integrate/output_sleep_light"),
        help="Directory where combined XML files will be saved.",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--page-duration", type=int, default=10, help="Page duration (seconds) for micro event model.")
    parser.add_argument(
        "--micro-event-types",
        nargs="+",
        default=["kcomplex", "spindle"],
        help="Micro event types to evaluate (e.g., kcomplex spindle).",
    )
    parser.add_argument("--th-mul", type=float, default=1.0, help="Threshold multiplier for micro event detection.")
    parser.add_argument(
        "--micro-stage-th",
        type=float,
        default=0.85,
        help="Fallback probability threshold for keeping micro events based on N1/N2 confidence.",
    )
    parser.add_argument(
        "--filter-micro-events-by-stage",
        dest="filter_micro_events_by_stage",
        action="store_true",
        default=True,
        help="Remove k-complex and spindle events in high-confidence (>=0.8) REM/Wake/N3 stages (default: enabled).",
    )
    parser.add_argument(
        "--no-filter-micro-events-by-stage",
        dest="filter_micro_events_by_stage",
        action="store_false",
        help="Disable removal of k-complex/spindle events based on high-confidence REM/Wake/N3 stages.",
    )
    parser.add_argument(
        "--filter-micro-from-non-nrem",
        dest="filter_micro_events_by_stage",
        action="store_true",
        help="Alias for --filter-micro-events-by-stage (deprecated).",
    )
    parser.add_argument(
        "--no-filter-micro-from-non-nrem",
        dest="filter_micro_events_by_stage",
        action="store_false",
        help="Alias for --no-filter-micro-events-by-stage (deprecated).",
    )
    parser.add_argument(
        "--high-conf-stage-threshold",
        type=float,
        default=0.8,
        help="Confidence threshold for removing micro events in REM/Wake/N3 stages.",
    )
    parser.add_argument(
        "--cascade-rule-updates",
        dest="cascade_rule_updates",
        action="store_true",
        default=True,
        help="Allow later epochs to see earlier rule adjustments when evaluating conditions (default: enabled).",
    )
    parser.add_argument(
        "--no-cascade-rule-updates",
        dest="cascade_rule_updates",
        action="store_false",
        help="Evaluate each epoch using original predictions, ignoring earlier rule adjustments.",
    )
    parser.add_argument(
        "--filter-micro-overlap-arousal",
        dest="filter_micro_overlap_arousal",
        action="store_true",
        default=True,
        help="Remove micro events that overlap predicted arousals (default: enabled).",
    )
    parser.add_argument(
        "--no-filter-micro-overlap-arousal",
        dest="filter_micro_overlap_arousal",
        action="store_false",
        help="Keep micro events even if they overlap predicted arousals.",
    )
    parser.add_argument(
        "--arousal-type",
        choices=["time", "spec", "union", "intersection"],
        default="spec",
        help="Inference head to use for arousal detection.",
    )
    parser.add_argument("--arousal-version", type=int, default=2)
    parser.add_argument("--num-channels", type=int, default=9, help="Number of channels expected by arousal model.")
    parser.add_argument("--fs", type=int, default=50, help="Sampling frequency used by sleep stage model.")
    parser.add_argument("--tag", type=str, default="", help="Optional tag passed to underlying models.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable loading pretrained weights for micro event models.",
    )
    parser.add_argument(
        "--low-conf-threshold",
        type=float,
        default=0.5,
        help="Low confidence threshold reserved for potential future use.",
    )
    parser.add_argument(
        '--report_confusion',
        action='store_true',
        help="Whether to report confusion matrix for sleep stage predictions.",
    )
    parser.add_argument(
        '--report-n1-n2-confusions',
        action='store_true',
        help="Print detailed N1/N2 confusion diagnostics.",
    )
    parser.add_argument(
        '--export-eog-events',
        action='store_true',
        help="Include predicted REM/SEM EOG events in the output XML.",
    )
    parser.add_argument(
        '--export-lct-events',
        action='store_true',
        help="Include predicted low chin tone events in the output XML.",
    )
    parser.add_argument(
        '--apply-final-postprocess',
        dest='final_postprocess',
        action='store_true',
        help="Apply run_postprocess(preds, 7) after association rules when computing final accuracy stats.",
    )
    parser.add_argument(
        '--no-final-postprocess',
        dest='final_postprocess',
        action='store_false',
        help="Skip the additional run_postprocess stage (default).",
    )
    parser.set_defaults(final_postprocess=False)
    parser.add_argument(
        '--start-time',
        dest='start_time',
        type=str,
        default=None,
        help="Manual recording start time (ISO format) used when ground-truth XML is unavailable.",
    )
    args = parser.parse_args(argv)
    if not hasattr(args, 'filter_micro_events_by_stage'):
        args.filter_micro_events_by_stage = True
    args.filter_micro_from_non_nrem = args.filter_micro_events_by_stage
    return args


def parse_timestamp(ts: str | None) -> datetime | None:
    if ts is None:
        return None
    for fmt in (XML_TIMESTAMP_FMT, "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unsupported timestamp format: {ts}")


def stage_name(stage_idx: int) -> str:
    return STAGE_ID_TO_NAME.get(stage_idx, f"S{stage_idx}")


def build_base_namespace(cli_args, edf_path: Path, start_time_str: str | None) -> SimpleNamespace:
    start_time_val = start_time_str
    if start_time_val is None:
        start_time_val = None
    return SimpleNamespace(
        edf=str(edf_path),
        dest=str(cli_args.output_dir),
        start_time=start_time_val,
        gpu=cli_args.gpu,
        ver=cli_args.arousal_version,
        num_channels=cli_args.num_channels,
        fs=cli_args.fs,
        tag=cli_args.tag,
        type=cli_args.arousal_type,
        seed=cli_args.seed,
        page_duration=cli_args.page_duration,
        event_type=None,
        pretrained=not cli_args.no_pretrained,
        th_mul=cli_args.th_mul,
    )


def add_stage_annotations(
    root,
    base_dt: datetime,
    offset_sec: float,
    original_preds: np.ndarray | None,
    preds,
    probs,
    truths,
    *,
    rule_suffix_map: dict[int, str] | None = None,
) -> float:
    end_sec = offset_sec
    for idx, (pred_val, prob_vec, true_val) in enumerate(zip(preds, probs, truths)):
        onset = base_dt + timedelta(seconds=offset_sec + idx * EPOCH_DURATION_SEC)
        pred_idx = int(pred_val)
        prob_row = np.asarray(prob_vec, dtype=float)
        confidence = float(prob_row[pred_idx]) if pred_idx < prob_row.size else float("nan")
        order = np.argsort(prob_row)[::-1]
        if order.size <= 1:
            second_idx = pred_idx
        else:
            second_idx = int(order[1])
        conf_suffix: str
        if (
            rule_suffix_map
            and idx in rule_suffix_map
            and original_preds is not None
            and idx < original_preds.size
        ):
            original_stage = int(original_preds[idx])
            original_conf = (
                float(prob_row[original_stage])
                if 0 <= original_stage < prob_row.size
                else float("nan")
            )
            original_conf_str = (
                f"{original_conf:.2f}"
                if math.isfinite(original_conf)
                else "nan"
            )
            new_conf_str = (
                f"{confidence:.2f}"
                if math.isfinite(confidence)
                else "nan"
            )
            conf_suffix = f"{original_conf_str}_{new_conf_str}"
        else:
            conf_suffix = (
                f"{confidence:.2f}"
                if math.isfinite(confidence)
                else "nan"
            )

        # if int(pred_val) == int(true_val):
        #     desc = f"TP_{stage_name(pred_idx)}_{conf_suffix}_{stage_name(second_idx)}"
        # else:
        #     desc = (
        #         f"FP_{stage_name(pred_idx)}_{stage_name(int(true_val))}"
        #         f"_{conf_suffix}_{stage_name(second_idx)}"
        #     )
        # if rule_suffix_map and idx in rule_suffix_map:
        #     desc = f"{desc}{rule_suffix_map[idx]}"
        desc = f"SLEEP_{stage_name(pred_idx)[-1]}"
        ann = ET.SubElement(root, "annotation")
        ET.SubElement(ann, "onset").text = onset.strftime(XML_TIMESTAMP_FMT)
        ET.SubElement(ann, "duration").text = f"{EPOCH_DURATION_SEC:.6f}"
        ET.SubElement(ann, "description").text = desc
        ET.SubElement(ann, "location").text = "EEG-F4"
        end_sec = max(end_sec, offset_sec + (idx + 1) * EPOCH_DURATION_SEC)
    return end_sec


def add_micro_event_annotations(root, base_dt: datetime, offset_sec: float, events_by_type) -> float:
    max_end_sec = offset_sec
    for event_type, channel_map in events_by_type.items():
        label = event_type.upper()
        for channel, events in channel_map.items():
            arr = np.asarray(events, dtype=int)
            if arr.size == 0:
                continue
            diff = np.diff(np.concatenate([[0], arr, [0]]))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for start_idx, end_idx in zip(starts, ends):
                duration_samples = end_idx - start_idx
                if duration_samples <= 0:
                    continue
                onset_sec = start_idx / MICRO_EVENT_FS
                duration_sec = duration_samples / MICRO_EVENT_FS
                onset_dt = base_dt + timedelta(seconds=offset_sec + onset_sec)
                ann = ET.SubElement(root, "annotation")
                ET.SubElement(ann, "onset").text = onset_dt.strftime(XML_TIMESTAMP_FMT)
                ET.SubElement(ann, "duration").text = f"{duration_sec:.6f}"
                ET.SubElement(ann, "description").text = label
                ET.SubElement(ann, "location").text = f"EEG-{channel}"
                max_end_sec = max(max_end_sec, offset_sec + onset_sec + duration_sec)
    return max_end_sec


def normalize_arousal_event_entry(event) -> tuple[float, float, float] | None:
    """Return (onset_sec, duration_sec, avg_conf) for supported event formats."""
    if isinstance(event, np.ndarray):
        event = event.tolist()
    if not isinstance(event, (list, tuple)) or len(event) < 2:
        return None
    onset_val = event[0]
    duration_val = event[1]
    confidence_val = event[2] if len(event) >= 3 else float("nan")

    try:
        onset_sec = float(onset_val)
        duration_sec = max(float(duration_val), 0.0)
    except (TypeError, ValueError):
        return None

    try:
        confidence = float(confidence_val)
    except (TypeError, ValueError):
        confidence = float("nan")

    return onset_sec, duration_sec, confidence


def iter_arousal_events(arousal_events):
    for event in arousal_events:
        parsed = normalize_arousal_event_entry(event)
        if parsed is None:
            continue
        onset_sec, duration_sec, confidence = parsed
        if duration_sec <= 0.0:
            continue
        yield onset_sec, duration_sec, confidence


def add_arousal_annotations(
    root,
    base_dt: datetime,
    arousal_events,
    truth_intervals: list[tuple[float, float]] | None = None,
) -> float:
    truth_events: list[tuple[float, float, float]] = []
    if truth_intervals:
        for entry in truth_intervals:
            if isinstance(entry, (list, tuple, np.ndarray)) and len(entry) >= 2:
                start_val, duration_val = entry[0], entry[1]
            else:
                start_val, duration_val = None, None
            try:
                start_sec = float(start_val)
                duration_sec = max(float(duration_val), 0.0)
            except (TypeError, ValueError):
                continue
            if duration_sec <= 0.0:
                continue
            truth_events.append((start_sec, duration_sec, start_sec + duration_sec))

    truth_hits = [False] * len(truth_events)
    use_truth_logic = bool(truth_events)
    max_end_sec = 0.0

    for onset_sec, duration_sec, avg_conf in iter_arousal_events(arousal_events):
        overlap_total = 0.0
        if use_truth_logic:
            event_end = onset_sec + duration_sec
            for idx, (truth_start, truth_duration, truth_end) in enumerate(truth_events):
                overlap_start = max(truth_start, onset_sec)
                overlap_end = min(truth_end, event_end)
                overlap = max(0.0, overlap_end - overlap_start)
                if overlap > 0.0:
                    overlap_total += overlap
                    truth_hits[idx] = True

        # if use_truth_logic and overlap_total > 0.0:
        #     ratio = overlap_total / duration_sec if duration_sec > 0 else 0.0
        #     ratio = max(0.0, min(ratio, 1.0))
        #     conf_str = f"{avg_conf:.3f}" if math.isfinite(avg_conf) else "nan"
        #     desc = f"TP_AROUS_{ratio:.3f}_{conf_str}"
        # elif use_truth_logic:
        #     conf_str = f"{avg_conf:.3f}" if math.isfinite(avg_conf) else "nan"
        #     desc = f"FP_AROUS_{conf_str}"
        # else:
        desc = "AROUS"
        onset_dt = base_dt + timedelta(seconds=onset_sec)
        ann = ET.SubElement(root, "annotation")
        ET.SubElement(ann, "onset").text = onset_dt.strftime(XML_TIMESTAMP_FMT)
        ET.SubElement(ann, "duration").text = f"{duration_sec:.6f}"
        ET.SubElement(ann, "description").text = desc
        ET.SubElement(ann, "location").text = "EEG-F3"
        max_end_sec = max(max_end_sec, onset_sec + duration_sec)

    if use_truth_logic:
        for hit, (truth_start, truth_duration, truth_end) in zip(truth_hits, truth_events):
            if hit:
                continue
            onset_dt = base_dt + timedelta(seconds=truth_start)
            ann = ET.SubElement(root, "annotation")
            ET.SubElement(ann, "onset").text = onset_dt.strftime(XML_TIMESTAMP_FMT)
            ET.SubElement(ann, "duration").text = f"{truth_duration:.6f}"
            ET.SubElement(ann, "description").text = "AROUS"
            ET.SubElement(ann, "location").text = "EEG-F3"
            max_end_sec = max(max_end_sec, truth_end)

    return max_end_sec


def add_eog_annotations(
    root,
    base_dt: datetime,
    events: list[EOGEvent],
    fs: float,
) -> float:
    max_end_sec = 0.0
    for event in events:
        onset_sec = float(event.start_idx) / fs
        duration = float(event.end_idx - event.start_idx) / fs
        onset_dt = base_dt + timedelta(seconds=onset_sec)
        ann = ET.SubElement(root, "annotation")
        ET.SubElement(ann, "onset").text = onset_dt.strftime(XML_TIMESTAMP_FMT)
        ET.SubElement(ann, "duration").text = f"{duration:.6f}"
        ET.SubElement(ann, "description").text = f"EOG-{event.event_type.upper()}"
        ET.SubElement(ann, "location").text = "LOC"
        score = getattr(event, 'mean_score', None)
        if score is not None:
            ET.SubElement(ann, "score").text = f"{float(score):.3f}"
        amp = getattr(event, 'max_amplitude_mv', None)
        if amp is not None:
            ET.SubElement(ann, "amplitude_mv").text = f"{float(amp):.3f}"
        max_end_sec = max(max_end_sec, onset_sec + duration)
    return max_end_sec


def add_low_chin_annotations(
    root,
    base_dt: datetime,
    events: list[LowChinEvent],
) -> float:
    max_end_sec = 0.0
    for event in events:
        onset_sec = float(event.start)
        duration = float(event.duration)
        onset_dt = base_dt + timedelta(seconds=onset_sec)
        ann = ET.SubElement(root, "annotation")
        ET.SubElement(ann, "onset").text = onset_dt.strftime(XML_TIMESTAMP_FMT)
        ET.SubElement(ann, "duration").text = f"{duration:.6f}"
        energy = float(event.energy) if event.energy is not None else float('nan')
        desc = "LOW_CHIN_TONE"
        ET.SubElement(ann, "description").text = desc
        ET.SubElement(ann, "location").text = "EEG-EMG"
        max_end_sec = max(max_end_sec, onset_sec + duration)
    return max_end_sec


def make_annotation_root(measurement_start: datetime) -> ET.Element:
    root = ET.Element("annotationlist")
    ET.SubElement(root, "recording_start_time").text = measurement_start.strftime(XML_TIMESTAMP_FMT)
    return root


def write_annotation_file(root: ET.Element, duration_sec: float, output_path: Path) -> Path:
    ET.SubElement(root, "recording_duration").text = f"{max(duration_sec, 0.0):.3f}"
    tree = ET.ElementTree(root)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:
        pass
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fp:
        fp.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(fp, encoding="UTF-8", xml_declaration=False)
    return output_path


def export_sleep_stage_xml(
    edf_path: Path,
    output_dir: Path,
    measurement_start: datetime,
    stage_offset_sec: float,
    base_preds: np.ndarray,
    adjusted_preds: np.ndarray,
    probs: np.ndarray,
    truths: np.ndarray | None,
    *,
    rule_suffix_map: dict[int, str] | None = None,
) -> Path:
    root = make_annotation_root(measurement_start)
    truths_for_xml = truths if truths is not None else np.asarray(adjusted_preds, dtype=int)
    coverage = add_stage_annotations(
        root,
        measurement_start,
        stage_offset_sec,
        base_preds,
        adjusted_preds,
        probs,
        truths_for_xml,
        rule_suffix_map=rule_suffix_map,
    )
    sleep_path = output_dir / f"{edf_path.stem}_SLEEP.xml"
    return write_annotation_file(root, coverage, sleep_path)


def export_micro_event_xml(
    edf_path: Path,
    output_dir: Path,
    measurement_start: datetime,
    micro_offset_sec: float,
    micro_event_results,
) -> Path:
    root = make_annotation_root(measurement_start)
    coverage = add_micro_event_annotations(
        root,
        measurement_start,
        micro_offset_sec,
        micro_event_results,
    )
    micro_path = output_dir / f"{edf_path.stem}_MICRO.xml"
    return write_annotation_file(root, coverage, micro_path)


def export_eog_xml(
    edf_path: Path,
    output_dir: Path,
    measurement_start: datetime,
    events: list[EOGEvent] | None,
    fs: float,
) -> Path:
    root = make_annotation_root(measurement_start)
    coverage = add_eog_annotations(root, measurement_start, events or [], fs)
    eog_path = output_dir / f"{edf_path.stem}_EOG.xml"
    return write_annotation_file(root, coverage, eog_path)


def export_low_chin_xml(
    edf_path: Path,
    output_dir: Path,
    measurement_start: datetime,
    events: list[LowChinEvent] | None,
) -> Path:
    root = make_annotation_root(measurement_start)
    coverage = add_low_chin_annotations(root, measurement_start, events or [])
    lct_path = output_dir / f"{edf_path.stem}_LOWCHIN.xml"
    return write_annotation_file(root, coverage, lct_path)


def ensure_channel_event_map(channel_map) -> dict[str, np.ndarray]:
    """Return a channel->mask mapping regardless of the input container shape."""
    if channel_map is None:
        return {}

    if hasattr(channel_map, "items"):
        return {str(ch): np.asarray(arr, dtype=int) for ch, arr in channel_map.items()}

    if isinstance(channel_map, np.ndarray):
        arr = np.asarray(channel_map)
        if arr.dtype == object:
            return ensure_channel_event_map(arr.tolist())
        arr = np.asarray(arr, dtype=int)
        if arr.ndim <= 1:
            return {"default": arr}
        return {f"ch{idx + 1}": np.asarray(arr[idx], dtype=int) for idx in range(arr.shape[0])}

    if isinstance(channel_map, (list, tuple)):
        if not channel_map:
            return {}
        if all(np.isscalar(item) for item in channel_map):
            return {"default": np.asarray(channel_map, dtype=int)}
        normalized: dict[str, np.ndarray] = {}
        for idx, entry in enumerate(channel_map):
            channel = None
            values = entry
            if isinstance(entry, tuple) and len(entry) == 2:
                key_candidate, val_candidate = entry
                if isinstance(key_candidate, str):
                    channel = key_candidate
                    values = val_candidate
                else:
                    values = val_candidate
            elif isinstance(entry, dict):
                channel = str(entry.get("channel")) if entry.get("channel") is not None else None
                values = entry.get("values", entry.get("data", entry.get("mask", [])))
            normalized[str(channel or f"ch{idx + 1}")] = np.asarray(values, dtype=int)
        return normalized

    return {"default": np.asarray(channel_map, dtype=int)}


def filter_micro_events_by_stage_confidence(
    micro_event_results: dict,
    sleep_probs: np.ndarray,
    micro_offset_sec: float,
    stage_offset_sec: float,
    *,
    confidence_threshold: float = 0.8,
) -> dict:
    """Drop micro-event samples falling in confident REM/Wake/N3 epochs."""
    if not isinstance(micro_event_results, dict):
        print(
            f"Warning: micro_event_results is not a dict (type: {type(micro_event_results)}), returning as-is",
        )
        return micro_event_results

    sleep_probs = np.asarray(sleep_probs, dtype=float)
    if sleep_probs.ndim != 2 or sleep_probs.shape[0] == 0:
        return micro_event_results

    filtered_results = {}
    exclude_stages = {0, 1, 4}

    for event_type, channel_map in micro_event_results.items():
        filtered_channels = {}
        for channel, events in channel_map.items():
            arr = np.asarray(events, dtype=int)
            if arr.size == 0:
                filtered_channels[channel] = arr
                continue

            keep_mask = np.ones(arr.size, dtype=bool)
            for sample_idx in range(arr.size):
                if arr[sample_idx] == 0:
                    continue

                sample_time_sec = micro_offset_sec + sample_idx / MICRO_EVENT_FS
                epoch_time_from_start = sample_time_sec - stage_offset_sec
                if epoch_time_from_start < 0:
                    continue

                epoch_idx = int(epoch_time_from_start / EPOCH_DURATION_SEC)
                if 0 <= epoch_idx < sleep_probs.shape[0]:
                    max_stage = int(np.argmax(sleep_probs[epoch_idx]))
                    max_confidence = float(sleep_probs[epoch_idx, max_stage])
                    if max_stage in exclude_stages and max_confidence >= confidence_threshold:
                        keep_mask[sample_idx] = False

            filtered_arr = arr.copy()
            filtered_arr[~keep_mask] = 0
            filtered_channels[channel] = filtered_arr

        filtered_results[event_type] = filtered_channels

    return filtered_results


def remove_micro_events_overlapping_intervals(
    micro_event_results: dict,
    micro_offset_sec: float,
    intervals: list[tuple[float, float]],
    *,
    target_event_types: set[str] | None = None,
) -> dict:
    """Zero-out micro-event samples that overlap with the provided intervals."""
    if not intervals or not isinstance(micro_event_results, dict):
        return micro_event_results
    merged_intervals = merge_intervals(intervals)
    if not merged_intervals:
        return micro_event_results
    targets = None
    if target_event_types:
        targets = {evt.lower() for evt in target_event_types}

    filtered_results: dict = {}
    for event_type, channel_map in micro_event_results.items():
        key = str(event_type).lower()
        if targets is not None and key not in targets:
            filtered_results[event_type] = channel_map
            continue

        filtered_channels: dict[str, np.ndarray] = {}
        for channel, events in channel_map.items():
            arr = np.asarray(events, dtype=int)
            if arr.size == 0:
                filtered_channels[channel] = arr
                continue
            mask = arr.copy()
            binary = (arr > 0).astype(int)
            diff = np.diff(np.concatenate(([0], binary, [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for start_idx, end_idx in zip(starts, ends):
                if end_idx <= start_idx:
                    continue
                start_sec = micro_offset_sec + start_idx / MICRO_EVENT_FS
                end_sec = micro_offset_sec + end_idx / MICRO_EVENT_FS
                if interval_has_overlap(merged_intervals, start_sec, end_sec):
                    mask[start_idx:end_idx] = 0
            filtered_channels[channel] = mask
        filtered_results[event_type] = filtered_channels

    return filtered_results


def build_sleep_label_path(edf_path: Path) -> Path:
    sleep_xml = str(edf_path).replace(".edf", "_SLEEP.xml")

    sleep_xml = sleep_xml.replace("EDF2", "EBX2/SLEEP") if "EDF2" in str(edf_path) else sleep_xml.replace("EDF", "EBX/SLEEP")
    print(sleep_xml)
    return Path(sleep_xml)


def build_arousal_label_path(edf_path: Path) -> Path:
    arousal_xml = str(edf_path).replace(".edf", "_AROUS.xml")
    if "EDF2" in str(edf_path):
        arousal_xml = arousal_xml.replace("EDF2", "EBX2/AROUS")
    else:
        arousal_xml = arousal_xml.replace("EDF", "EBX/AROUS")
    return Path(arousal_xml)


def load_arousal_truth_intervals(
    arousal_path: Path,
    measurement_start: datetime,
) -> list[tuple[float, float]]:
    events = load_arousal_annotations(str(arousal_path))
    measurement_start = measurement_start.replace(tzinfo=None)
    intervals: list[tuple[float, float]] = []
    for event in events:
        description = (event.get("description") or "").upper()
        if "AROUS" not in description:
            continue
        onset_dt = event.get("onset")
        if onset_dt is None:
            continue
        onset_dt = onset_dt.replace(tzinfo=None)
        start_sec = (onset_dt - measurement_start).total_seconds()
        duration = float(event.get("duration", 0.0))
        if not math.isfinite(duration) or duration <= 0.0:
            continue
        intervals.append((start_sec, duration))
    return intervals


def intervals_to_mask(
    intervals: list[tuple[float, float]],
    *,
    start_sec: float,
    end_sec: float,
    fs: int,
) -> np.ndarray:
    total_duration = max(end_sec - start_sec, 0.0)
    if total_duration <= 0.0 or fs <= 0:
        return np.zeros(0, dtype=int)

    n_samples = max(1, int(math.ceil(total_duration * fs)))
    mask = np.zeros(n_samples, dtype=int)
    if not intervals:
        return mask

    for entry in intervals:
        if isinstance(entry, (list, tuple, np.ndarray)) and len(entry) >= 2:
            onset = float(entry[0])
            duration = float(entry[1])
        else:
            continue
        rel_start = onset - start_sec
        rel_end = rel_start + duration
        if rel_end <= 0.0 or rel_start >= total_duration:
            continue
        start_idx = max(int(math.floor(rel_start * fs)), 0)
        end_idx = min(int(math.ceil(rel_end * fs)), n_samples)
        if end_idx > start_idx:
            mask[start_idx:end_idx] = 1
    return mask


def compute_arousal_f1(
    pred_intervals: list[tuple[float, float]],
    truth_intervals: list[tuple[float, float]],
    *,
    eval_start_sec: float,
    eval_end_sec: float,
    fs: int,
) -> float:
    if fs <= 0 or eval_end_sec <= eval_start_sec:
        return math.nan

    pred_mask = intervals_to_mask(pred_intervals, start_sec=eval_start_sec, end_sec=eval_end_sec, fs=fs)
    truth_mask = intervals_to_mask(truth_intervals, start_sec=eval_start_sec, end_sec=eval_end_sec, fs=fs)

    if pred_mask.size == 0 or truth_mask.size == 0:
        return math.nan

    if pred_mask.size != truth_mask.size:
        min_len = min(pred_mask.size, truth_mask.size)
        pred_mask = pred_mask[:min_len]
        truth_mask = truth_mask[:min_len]

    return float(f1_score(truth_mask, pred_mask, zero_division=0))


def align_lengths(preds, probs, truths):
    lengths = [len(preds), len(probs)]
    if truths is not None:
        lengths.append(len(truths))
    min_len = min(lengths)
    preds_trim = np.asarray(preds[:min_len], dtype=int)
    probs_trim = np.asarray(probs[:min_len], dtype=float)
    truths_trim = None if truths is None else np.asarray(truths[:min_len], dtype=int)
    return preds_trim, probs_trim, truths_trim


def compute_accuracy(preds: np.ndarray, truths: np.ndarray | None) -> float:
    if truths is None or truths.size == 0:
        return math.nan
    if preds.size == 0:
        return math.nan
    preds_arr = np.asarray(preds, dtype=int)
    truths_arr = np.asarray(truths, dtype=int)
    usable = min(preds_arr.size, truths_arr.size)
    preds_arr = preds_arr[:usable]
    truths_arr = truths_arr[:usable]
    valid_mask = truths_arr != -1
    if not np.any(valid_mask):
        return math.nan
    return float((preds_arr[valid_mask] == truths_arr[valid_mask]).mean())


def filtered_preds_truths(
    preds: np.ndarray,
    truths: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    if truths is None:
        return np.array([]), np.array([])
    preds_arr = np.asarray(preds, dtype=int)
    truths_arr = np.asarray(truths, dtype=int)
    usable = min(preds_arr.size, truths_arr.size)
    preds_arr = preds_arr[:usable]
    truths_arr = truths_arr[:usable]
    mask = truths_arr != -1
    return preds_arr[mask], truths_arr[mask]


def per_stage_accuracy(preds: np.ndarray, truths: np.ndarray | None) -> dict[int, float]:
    stage_acc: dict[int, float] = {}
    preds_filt, truths_filt = filtered_preds_truths(preds, truths)
    if truths_filt.size == 0:
        return stage_acc
    for stage in STAGE_ID_TO_NAME:
        mask = truths_filt == stage
        if not np.any(mask):
            continue
        stage_acc[stage] = float((preds_filt[mask] == truths_filt[mask]).mean())
    return stage_acc


def apply_stage_thresholds(
    base_preds: np.ndarray,
    probs: np.ndarray,
    thresholds: dict[int, float],
) -> np.ndarray:
    if probs.ndim != 2:
        return base_preds.copy()

    new_preds = base_preds.copy()
    n_classes = probs.shape[1]
    for idx, prob_row in enumerate(probs):
        order = np.argsort(prob_row)[::-1]
        assigned = base_preds[idx]
        for candidate_idx in order:
            if candidate_idx >= n_classes:
                continue
            threshold = float(thresholds.get(int(candidate_idx), 0.0))
            if prob_row[candidate_idx] >= threshold:
                assigned = int(candidate_idx)
                break
        else:
            if order.size:
                assigned = int(order[0])
        new_preds[idx] = assigned
    return new_preds


def collect_stage_confidence_stats(
    preds: np.ndarray,
    probs: np.ndarray,
    truths: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    if probs.ndim != 2:
        return {}

    stats: dict[int, dict[str, np.ndarray]] = {}
    n_classes = probs.shape[1]
    for stage in STAGE_ID_TO_NAME:
        mask = preds == stage
        if not np.any(mask) or stage >= n_classes:
            stats[stage] = {"tp": np.array([]), "fp": np.array([])}
            continue
        stage_probs = probs[mask, stage]
        stage_truths = truths[mask]
        tp_mask = stage_truths == stage
        stats[stage] = {
            "tp": stage_probs[tp_mask],
            "fp": stage_probs[~tp_mask],
        }
    return stats


def quantised_candidates(values: np.ndarray, *, max_points: int = 50) -> np.ndarray:
    if values.size == 0:
        return np.array([0.0])
    values = np.clip(values, 0.0, 1.0)
    unique_vals = np.unique(values)
    if unique_vals.size <= max_points:
        enlarged = np.unique(
            np.concatenate([unique_vals, np.clip(unique_vals + 1e-4, 0.0, 1.0)])
        )
        return np.unique(np.concatenate([[0.0], enlarged, [1.0]]))
    qs = np.linspace(0.0, 1.0, max_points)
    sampled = np.quantile(values, qs)
    sampled = np.clip(sampled, 0.0, 1.0)
    enlarged = np.unique(
        np.concatenate([sampled, np.clip(sampled + 1e-4, 0.0, 1.0)])
    )
    return np.unique(np.concatenate([[0.0], enlarged, [1.0]]))


def find_optimal_stage_thresholds(
    base_preds: np.ndarray,
    probs: np.ndarray,
    truths: np.ndarray,
    stats: dict[int, dict[str, np.ndarray]],
) -> dict[int, float]:
    thresholds = {stage: 0.0 for stage in STAGE_ID_TO_NAME}
    if probs.ndim != 2 or truths.size == 0:
        return thresholds

    original_preds = base_preds.copy()
    current_preds = apply_stage_thresholds(original_preds, probs, thresholds)
    current_accuracy = compute_accuracy(current_preds, truths)
    for stage in STAGE_ID_TO_NAME:
        stage_stats = stats.get(stage, {"tp": np.array([]), "fp": np.array([])})
        confidence_pool = np.concatenate(
            [stage_stats.get("tp", np.array([])), stage_stats.get("fp", np.array([]))]
        )
        if confidence_pool.size == 0:
            continue
        candidates = quantised_candidates(confidence_pool)
        best_threshold = thresholds[stage]
        best_accuracy = current_accuracy
        for candidate in candidates:
            temp_thresholds = thresholds.copy()
            temp_thresholds[stage] = float(candidate)
            candidate_preds = apply_stage_thresholds(original_preds, probs, temp_thresholds)
            acc = compute_accuracy(candidate_preds, truths)
            if acc > best_accuracy + 1e-6:
                best_accuracy = acc
                best_threshold = float(candidate)
        thresholds[stage] = best_threshold
        if abs(best_accuracy - current_accuracy) > 1e-9:
            current_accuracy = best_accuracy
            current_preds = apply_stage_thresholds(original_preds, probs, thresholds)
    return thresholds


def print_confidence_statistics(edf_name: str, stats: dict[int, dict[str, np.ndarray]]):
    print(f"{edf_name}: stage confidence statistics")
    for stage in STAGE_ID_TO_NAME:
        stage_name_str = stage_name(stage)
        stage_stats = stats.get(stage, {"tp": np.array([]), "fp": np.array([])})
        tp_vals = stage_stats.get("tp", np.array([]))
        fp_vals = stage_stats.get("fp", np.array([]))

        def summary(values: np.ndarray) -> str:
            if values.size == 0:
                return "n=0"
            return (
                f"n={values.size}, mean={values.mean():.3f}, std={values.std():.3f}, "
                f"p25={np.percentile(values, 25):.3f}, p50={np.percentile(values, 50):.3f}, "
                f"p75={np.percentile(values, 75):.3f}"
            )

        print(f"  Stage {stage_name_str}: TP[{summary(tp_vals)}], FP[{summary(fp_vals)}]")


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    sorted_intervals = sorted(
        (float(start), float(end)) for start, end in intervals if float(end) > float(start)
    )
    if not sorted_intervals:
        return []
    merged: list[tuple[float, float]] = []
    current_start, current_end = sorted_intervals[0]
    for start, end in sorted_intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end
    merged.append((current_start, current_end))
    return merged


def collect_micro_event_intervals(micro_event_results, micro_offset_sec: float) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for channel_map in micro_event_results.values():
        for events in channel_map.values():
            arr = np.asarray(events, dtype=int)
            if arr.size == 0:
                continue
            binary = (arr > 0).astype(int)
            diff = np.diff(np.concatenate(([0], binary, [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for start_idx, end_idx in zip(starts, ends):
                if end_idx <= start_idx:
                    continue
                start_sec = micro_offset_sec + start_idx / MICRO_EVENT_FS
                end_sec = micro_offset_sec + end_idx / MICRO_EVENT_FS
                intervals.append((start_sec, end_sec))
    return merge_intervals(intervals)


def convert_micro_events_by_type(micro_event_results, micro_offset_sec: float):
    lookup: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for event_type, channel_map in micro_event_results.items():
        key = event_type.lower()
        for channel, events in channel_map.items():
            arr = np.asarray(events, dtype=int)
            if arr.size == 0:
                continue
            binary = (arr > 0).astype(int)
            diff = np.diff(np.concatenate(([0], binary, [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            for start_idx, end_idx in zip(starts, ends):
                if end_idx <= start_idx:
                    continue
                start_sec = micro_offset_sec + start_idx / MICRO_EVENT_FS
                end_sec = micro_offset_sec + end_idx / MICRO_EVENT_FS
                lookup[key].append((start_sec, end_sec, channel))
    for key in lookup:
        lookup[key].sort()
    return lookup


def is_occipital_channel(channel: str) -> bool:
    upper = channel.upper()
    return upper.startswith("O") or upper.startswith("O-") or upper.startswith("O ")


def count_micro_event_segments(channel_map) -> int:
    total = 0
    for events in channel_map.values():
        arr = np.asarray(events, dtype=int)
        if arr.size == 0:
            continue
        binary = (arr > 0).astype(int)
        diff = np.diff(np.concatenate(([0], binary, [0])))
        total += int(np.count_nonzero(diff == 1))
    return total


def arousal_events_to_intervals(arousal_events) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for onset_sec, duration_sec, _ in iter_arousal_events(arousal_events):
        end_sec = onset_sec + duration_sec
        if end_sec <= onset_sec:
            continue
        intervals.append((onset_sec, end_sec))
    return merge_intervals(intervals)


def count_interval_overlaps(intervals: list[tuple[float, float]], start_sec: float, end_sec: float) -> int:
    if start_sec >= end_sec or not intervals:
        return 0
    count = 0
    for interval_start, interval_end in intervals:
        if interval_end <= start_sec:
            continue
        if interval_start >= end_sec:
            break
        count += 1
    return count


def interval_has_overlap(intervals: list[tuple[float, float]], start_sec: float, end_sec: float) -> bool:
    if start_sec >= end_sec or not intervals:
        return False
    for interval_start, interval_end in intervals:
        if interval_end <= start_sec:
            continue
        if interval_start >= end_sec:
            break
        if interval_start < end_sec:
            return True
    return False


def micro_hits(
    micro_lookup: dict[str, list[tuple[float, float, str]]],
    event_type: str,
    start_sec: float,
    end_sec: float,
) -> list[tuple[float, float, str]]:
    hits: list[tuple[float, float, str]] = []
    for event_start, event_end, channel in micro_lookup.get(event_type, []):
        if event_end <= start_sec:
            continue
        if event_start >= end_sec:
            break
        hits.append((event_start, event_end, channel))
    return hits


def has_micro_evidence(
    micro_lookup: dict[str, list[tuple[float, float, str]]],
    start_sec: float,
    end_sec: float,
    *,
    ignore_single_occipital: bool = True,
) -> bool:
    k_hits = micro_hits(micro_lookup, "kcomplex", start_sec, end_sec)
    if ignore_single_occipital and len(k_hits) == 1:
        if is_occipital_channel(k_hits[0][2]):
            k_hits = []
    s_hits = micro_hits(micro_lookup, "spindle", start_sec, end_sec)
    return bool(k_hits or s_hits)


def epoch_window(stage_offset_sec: float, epoch_idx: int) -> tuple[float, float, float]:
    start = stage_offset_sec + epoch_idx * EPOCH_DURATION_SEC
    mid = start + HALF_EPOCH_SEC
    end = start + EPOCH_DURATION_SEC
    return start, mid, end


def stage_probability(probs: np.ndarray, epoch_idx: int, stage: int) -> float:
    if probs.ndim != 2:
        return float("nan")
    if epoch_idx >= probs.shape[0] or stage >= probs.shape[1] or stage < 0:
        return float("nan")
    try:
        return float(probs[epoch_idx, stage])
    except (IndexError, ValueError):
        return float("nan")


def build_rule_suffix_map(
    original_preds: np.ndarray,
    adjusted_preds: np.ndarray,
    rule_lookup: dict[int, dict[str, object]],
) -> dict[int, str]:
    suffix_map: dict[int, str] = {}
    for idx, new_stage in enumerate(adjusted_preds):
        orig_stage = int(original_preds[idx]) if idx < original_preds.size else None
        if orig_stage is None or orig_stage == int(new_stage):
            continue
        info = rule_lookup.get(idx)
        if not info:
            continue
        rule_name = info.get("rule_name") or RULE_NAMES.get(info.get("rule_no"), "custom")
        suffix_map[idx] = (
            f"_AS({stage_name(orig_stage)}-{stage_name(int(new_stage))})_{rule_name}"
        )
    return suffix_map


def apply_association_rules(
    base_preds: np.ndarray,
    probs: np.ndarray,
    *,
    stage_offset_sec: float,
    micro_lookup,
    arousal_intervals,
    eog_intervals,
    low_chin_intervals,
    truths: np.ndarray | None = None,
    cascade_rule_updates: bool = True,
) -> tuple[np.ndarray, list[dict[str, object]], dict[int, int]]:
    if base_preds.size == 0:
        return base_preds.copy(), [], {}

    adjusted = base_preds.copy()
    base_snapshot = np.asarray(base_preds, dtype=int).copy()
    micro_lookup = micro_lookup or {}
    arousal_intervals = arousal_intervals or []
    eog_intervals = eog_intervals or []
    low_chin_intervals = low_chin_intervals or []
    change_log: list[dict[str, object]] = []
    rule_lookup: dict[int, dict[str, object]] = {}
    n_epochs = adjusted.size
    if probs.ndim == 2 and probs.shape[0] >= n_epochs:
        max_probs = probs.max(axis=1)
    else:
        max_probs = np.zeros(n_epochs, dtype=float)
    truths_arr = None if truths is None else np.asarray(truths, dtype=int)
    applied_rule_priority: dict[int, int] = {}
    evaluation_view = adjusted if cascade_rule_updates else base_snapshot.copy()

    def stage_for_eval(epoch_idx: int) -> int:
        if epoch_idx < 0 or epoch_idx >= evaluation_view.size:
            return 0
        return int(evaluation_view[epoch_idx])

    def is_rule_locked(epoch_idx: int) -> bool:
        if epoch_idx < base_snapshot.size and base_snapshot[epoch_idx] == 4:
            return True
        if epoch_idx < max_probs.size and max_probs[epoch_idx] >= RULE_CONFIDENCE_LOCK:
            return True
        if epoch_idx < max_probs.size and max_probs[epoch_idx] <= 0.15:
            return True
        
        return False

    def has_arousal_priority(epoch_idx: int) -> bool:
        priority = applied_rule_priority.get(epoch_idx)
        return priority is not None and priority <= AROUSAL_PRIORITY_THRESHOLD

    def neighbor_summary(epoch_idx: int, offset: int) -> tuple[str | None, str | None]:
        if truths_arr is None:
            return None, None
        target_idx = epoch_idx + offset
        if target_idx < 0 or target_idx >= n_epochs or target_idx >= truths_arr.size:
            return None, None
        truth_val = int(truths_arr[target_idx])
        if truth_val < 0:
            return None, None
        predicted_stage = int(adjusted[target_idx])
        status = "TP" if predicted_stage == truth_val else "FP"
        pair = f"{stage_name(predicted_stage)}->{stage_name(truth_val)}"
        return status, pair

    def fallback_stage(epoch_idx: int, exclude_stage: int) -> int:
        if probs.ndim != 2 or epoch_idx >= probs.shape[0]:
            return exclude_stage
        order = np.argsort(probs[epoch_idx])[::-1]
        for candidate in order:
            candidate = int(candidate)
            if candidate == exclude_stage:
                continue
            if candidate in STAGE_ID_TO_NAME:
                return candidate
        return exclude_stage

    def record_change(epoch_idx: int, new_stage: int, rule_no: int, reason: str, *, priority: int | None = None, force: bool = False) -> bool:
        if not force and is_rule_locked(epoch_idx):
            return False
        current_stage = int(adjusted[epoch_idx])
        if current_stage == new_stage:
            return False
        
        changed_prob = stage_probability(probs, epoch_idx, new_stage)
        if not force and changed_prob <= RULE_PREVENTION_THRESHOLD:
            return False

        rule_priority = RULE_PRIORITY_MAP.get(rule_no, 1) if priority is None else priority
        existing_priority = applied_rule_priority.get(epoch_idx)
        if existing_priority is not None and rule_priority >= existing_priority:
            return False
        rule_name = RULE_NAMES.get(rule_no, 'custom')
        truth_stage_name = None
        original_correct = None
        adjusted_correct = None
        if truths_arr is not None and epoch_idx < truths_arr.size:
            truth_val = int(truths_arr[epoch_idx])
            if truth_val >= 0:
                truth_stage_name = stage_name(truth_val)
                original_correct = current_stage == truth_val
                adjusted_correct = new_stage == truth_val
        prev_status, prev_pair = neighbor_summary(epoch_idx, -1)
        next_status, next_pair = neighbor_summary(epoch_idx, 1)
        entry = {
            "epoch": epoch_idx,
            "from_stage": stage_name(current_stage),
            "to_stage": stage_name(new_stage),
            "rule": f"rule_{rule_name}",
            "rule_no": rule_no,
            "rule_name": rule_name,
            "confidence": stage_probability(probs, epoch_idx, current_stage),
            "max_prob": float(max_probs[epoch_idx]) if epoch_idx < max_probs.size else float('nan'),
            "truth_stage": truth_stage_name,
            "original_correct": original_correct,
            "adjusted_correct": adjusted_correct,
            "prev_tp_status": prev_status,
            "prev_pred_true": prev_pair,
            "next_tp_status": next_status,
            "next_pred_true": next_pair,
            "reason": reason,
        }
        change_log.append(entry)
        adjusted[epoch_idx] = new_stage
        if cascade_rule_updates:
            evaluation_view[epoch_idx] = new_stage
        applied_rule_priority[epoch_idx] = rule_priority
        rule_lookup[epoch_idx] = {"rule_no": rule_no, "rule_name": rule_name}
        return True

    def has_eog(idx: int) -> bool:
        start, _, end = epoch_window(stage_offset_sec, idx)
        return interval_has_overlap(eog_intervals, start, end)

    def has_low_chin(idx: int) -> bool:
        start, _, end = epoch_window(stage_offset_sec, idx)
        return interval_has_overlap(low_chin_intervals, start, end)

    def arousal_in_front(idx: int) -> bool:
        start, mid, _ = epoch_window(stage_offset_sec, idx)
        if interval_has_overlap(arousal_intervals, start, mid):
            return True
        for interval_start, _ in arousal_intervals:
            if start <= interval_start <= mid:
                return True
        return False

    def arousal_in_back(idx: int) -> bool:
        _, mid, end = epoch_window(stage_offset_sec, idx)
        return interval_has_overlap(arousal_intervals, mid, end)

    def micro_front(idx: int) -> bool:
        start, mid, _ = epoch_window(stage_offset_sec, idx)
        return has_micro_evidence(micro_lookup, start, mid)

    def micro_back(idx: int) -> bool:
        _, mid, end = epoch_window(stage_offset_sec, idx)
        return has_micro_evidence(micro_lookup, mid, end)

    def epoch_has_arousal(idx: int) -> bool:
        if idx < 0 or idx >= n_epochs:
            return False
        start, _, end = epoch_window(stage_offset_sec, idx)
        return interval_has_overlap(arousal_intervals, start, end)

    def apply_rem_low_confidence_bridge(idx: int) -> bool:
        if is_rule_locked(idx):
            return False
        if stage_for_eval(idx) != 1:
            return False
        rem_prob = stage_probability(probs, idx, 1)
        if not (math.isfinite(rem_prob) and 0.2 <= rem_prob <= 0.75):
            return False
        prev_rem = stage_for_eval(idx - 1) == 1 if idx - 1 >= 0 else False
        next_rem = stage_for_eval(idx + 1) == 1 if idx + 1 < n_epochs else False
        if has_eog(idx) or (prev_rem and next_rem):
            return False
        fallback = fallback_stage(idx, 1)
        if fallback == 1:
            return False
        reason = (
            f"Low-confidence REM (p={rem_prob:.2f}) without EOG or REM neighbors -> {stage_name(fallback)}"
        )
        return record_change(idx, fallback, REM_LOW_CONFIDENCE_BRIDGE_RULE, reason)

    def apply_front_arousal_rule(idx: int) -> bool:
        if is_rule_locked(idx):
            return False
        if stage_for_eval(idx) != 3:
            return False
        if not arousal_in_front(idx):
            return False
        # if micro_front(idx):
        #     return False
        # arousal이 mid 안에 끝나고, arousal 이후 mid 안에 micro가 있으면 패스
        start, mid, _ = epoch_window(stage_offset_sec, idx)
        for interval_start, interval_end in arousal_intervals:
            if start <= interval_end <= mid and has_micro_evidence(micro_lookup, interval_end, mid):
                return False
            
        n2_prob = stage_probability(probs, idx, 3)
        if math.isfinite(n2_prob) and n2_prob > 0.95:
            return False
        reason = "Front-half arousal inside N2 -> downgrade to N1"
        return record_change(idx, 2, FRONT_AROUSAL_RULE, reason)

    def apply_post_arousal_rule(idx: int) -> bool:
        if stage_for_eval(idx) != 3:
            return False
        if not arousal_in_back(idx):
            return False
        prev_idx = idx - 1
        if prev_idx < 0 or not epoch_has_arousal(prev_idx):
            return False
        next_idx = idx + 1
        if next_idx >= n_epochs:
            return False
        if stage_for_eval(next_idx) == 0:
            return False
        next_start, next_mid, _ = epoch_window(stage_offset_sec, next_idx)
        next_has_micro = has_micro_evidence(micro_lookup, next_start, next_mid)
        next_front_arousal = interval_has_overlap(arousal_intervals, next_start, next_mid)
        if next_has_micro and not next_front_arousal:
            return False
        reason = "Tail arousal after N2 -> downgrade next epoch to N1"
        if not record_change(next_idx, 2, POST_AROUSAL_RULE, reason, force=True):
            return False
        # cursor = next_idx + 1
        # while cursor < n_epochs:
        #     if stage_for_eval(cursor) == 0:
        #         cursor += 1
        #         continue
        #     n2_prob = stage_probability(probs, cursor, 3)
        #     if math.isfinite(n2_prob) and n2_prob >= N2_CONFIDENCE_THRESHOLD:
        #         break
        #     c_start, c_mid, _ = epoch_window(stage_offset_sec, cursor)
        #     if has_micro_evidence(micro_lookup, c_start, c_mid):
        #         break
        #     reason = (
        #         f"Maintain N1 after tail arousal until micro evidence or N2 prob>=0.70 (n2_prob={n2_prob:.2f})"
        #     )
        #     if not record_change(cursor, 2, POST_AROUSAL_RULE, reason, force=True):
        #         break
        #     cursor += 1
        return True

    def apply_arousal_prev_no_micro_rule(idx: int) -> bool:
        if idx <= 0 or is_rule_locked(idx):
            return False
        if stage_for_eval(idx) != 3:
            return False
        prev_idx = idx - 1
        if stage_for_eval(prev_idx) != 2:
            return False
        if not epoch_has_arousal(prev_idx):
            return False
        if not arousal_in_back(prev_idx):
            return False
        start, _, end = epoch_window(stage_offset_sec, idx)
        if has_micro_evidence(micro_lookup, start, end):
            return False
        current_has_arousal = epoch_has_arousal(idx)
        n2_prob = stage_probability(probs, idx, 3)
        force_due_to_double_arousal = current_has_arousal
        high_conf_n2 = math.isfinite(n2_prob) and n2_prob >= N2_CONFIDENCE_THRESHOLD
        if high_conf_n2 and not force_due_to_double_arousal:
            return False
        if force_due_to_double_arousal:
            reason = (
                "Prev & current arousal span N1->N2 transition -> force revert to N1"
            )
        else:
            prob_str = f" (n2_prob={n2_prob:.2f})" if math.isfinite(n2_prob) else ""
            reason = (
                "Prev arousal persists past midpoint without micro evidence -> revert to N1"
                f"{prob_str}"
            )
        return record_change(idx, 2, AROUSAL_PREV_NO_MICRO_RULE, reason)

    def apply_eog_force_rem_rule(idx: int) -> bool:
        # if is_rule_locked(idx):
        #     return False
        if stage_for_eval(idx) == 1:
            return False
        if not has_eog(idx):
            return False
        rem_prob = stage_probability(probs, idx, 1)
        # if not (math.isfinite(rem_prob) and rem_prob >= 0.2):
        #     return False
        reason = f"Rapid eye movement detected (REM prob={rem_prob:.2f}) -> force REM"
        return record_change(idx, 1, EOG_REM_FORCE_RULE, reason, force=True)

    def apply_high_conf_singleton_rule(idx: int) -> bool:
        if idx < 1 or idx >= n_epochs - 1 or is_rule_locked(idx):
            return False
        prev_stage = stage_for_eval(idx - 1)
        next_stage = stage_for_eval(idx + 1)
        current_stage = stage_for_eval(idx)
        
        if prev_stage != next_stage or current_stage == prev_stage:
            return False
        # if prev_stage != 0 or next_stage != 0: # only apply for singleton to WAKE
        #     return False
        if not ((prev_stage == 0 and next_stage == 0) or (prev_stage == 1 and next_stage == 1)):
            return False
        
        prev_conf = max_probs[idx - 1] if idx - 1 < max_probs.size else 0.0
        next_conf = max_probs[idx + 1] if idx + 1 < max_probs.size else 0.0
        if prev_conf < HIGH_CONF_NEIGHBOR_THRESHOLD or next_conf < HIGH_CONF_NEIGHBOR_THRESHOLD:
            return False
        reason = (
            f"High-confidence neighbours ({prev_conf:.2f}/{next_conf:.2f}) align singleton to {stage_name(prev_stage)}"
        )
        priority_override = None
        existing_priority = applied_rule_priority.get(idx)
        if existing_priority is not None and existing_priority <= AROUSAL_PRIORITY_THRESHOLD:
            priority_override = existing_priority - 1
        return record_change(
            idx,
            prev_stage,
            HIGH_CONF_SINGLETON_RULE,
            reason,
            priority=priority_override,
        )

    rule_handlers = {
        REM_LOW_CONFIDENCE_BRIDGE_RULE: apply_rem_low_confidence_bridge,
        FRONT_AROUSAL_RULE: apply_front_arousal_rule,
        POST_AROUSAL_RULE: apply_post_arousal_rule,
        AROUSAL_PREV_NO_MICRO_RULE: apply_arousal_prev_no_micro_rule,
        HIGH_CONF_SINGLETON_RULE: apply_high_conf_singleton_rule,
        EOG_REM_FORCE_RULE: apply_eog_force_rem_rule,
    }

    for idx in range(n_epochs):
        if is_rule_locked(idx):
            continue
        if has_arousal_priority(idx) and stage_for_eval(idx) != 0:
            continue
        for rule_no in RULE_APPLICATION_SEQUENCE[: -1]:  # Exclude the EOG_REM_FORCE_RULE for now
            handler = rule_handlers[rule_no]
            applied = handler(idx)
            if applied:
                break
        # If no rule was applied, we can still check the EOG_REM_FORCE_RULE
        # rule_handlers[EOG_REM_FORCE_RULE](idx)

    return adjusted, change_log, rule_lookup


def print_change_log(title: str, change_log: list[dict[str, object]]):
    if not change_log:
        print(f"{title}: no association adjustments required.")
        return

    print(f"{title}: {len(change_log)} epoch(s) adjusted by association rules")
    for entry in change_log:
        epoch = int(entry.get("epoch", -1))
        from_stage = entry.get("from_stage", "?")
        to_stage = entry.get("to_stage", "?")
        rule = entry.get("rule", "rule")
        confidence = float(entry.get("confidence", float("nan")))
        max_prob = float(entry.get("max_prob", float("nan")))
        conf_str = f"conf={confidence:.2f}" if math.isfinite(confidence) else "conf=nan"
        max_str = f"max_prob={max_prob:.2f}" if math.isfinite(max_prob) else "max_prob=nan"
        reason = entry.get("reason", "")
        truth_stage = entry.get("truth_stage")
        original_correct = entry.get("original_correct")
        adjusted_correct = entry.get("adjusted_correct")
        prev_status = entry.get("prev_tp_status")
        prev_pair = entry.get("prev_pred_true")
        next_status = entry.get("next_tp_status")
        next_pair = entry.get("next_pred_true")
        if truth_stage is None:
            outcome = "result=unknown"
            truth_str = "truth=NA"
        else:
            truth_str = f"truth={truth_stage}"
            if original_correct and adjusted_correct:
                outcome = "result=still_correct"
            elif (original_correct is False) and (adjusted_correct is True):
                outcome = "result=corrected"
            elif (original_correct is True) and (adjusted_correct is False):
                outcome = "result=now_wrong"
            elif (adjusted_correct is False):
                outcome = "result=still_wrong"
            else:
                outcome = "result=unknown"
        if prev_status is None:
            prev_str = "prev=NA"
        else:
            prev_pair_str = prev_pair if prev_pair is not None else "NA"
            prev_str = f"prev={prev_status}({prev_pair_str})"
        if next_status is None:
            next_str = "next=NA"
        else:
            next_pair_str = next_pair if next_pair is not None else "NA"
            next_str = f"next={next_status}({next_pair_str})"
        print(
            f"  Epoch {epoch:04d} {from_stage}->{to_stage} [{rule}] ({conf_str}, {max_str}, {truth_str}, {outcome}, {prev_str}, {next_str}) {reason}"
        )


def summarize_rule_effects(change_log: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "corrected": 0, "harmed": 0})
    for entry in change_log:
        rule_name = entry.get("rule_name") or entry.get("rule") or "unknown"
        stats = summary[rule_name]
        stats["total"] += 1
        original_correct = entry.get("original_correct")
        adjusted_correct = entry.get("adjusted_correct")
        if original_correct is False and adjusted_correct is True:
            stats["corrected"] += 1
        elif original_correct is True and adjusted_correct is False:
            stats["harmed"] += 1
    return summary


def print_rule_effects(summary: dict[str, dict[str, int]]):
    if not summary:
        print("[association] rule impact summary: no rule adjustments.")
        return
    print("[association] rule impact summary:")
    for rule_name in sorted(summary.keys()):
        stats = summary[rule_name]
        print(
            f"  {rule_name}: total={stats['total']}, corrected={stats['corrected']}, harmed={stats['harmed']}"
        )


def _format_accuracy(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "NA"
    return f"{value:.3f}"


def print_final_summary(file_summaries: list[dict[str, object]]):
    if not file_summaries:
        return

    print("\n===== File Accuracy Summary =====")
    for summary in file_summaries:
        file_name = summary.get("file", "unknown")
        acc_before = summary.get("accuracy_before")
        acc_after = summary.get("accuracy_after")
        acc_post = summary.get("accuracy_postprocess")
        valid_samples = int(summary.get("valid_samples", 0) or 0)
        delta = math.nan
        if isinstance(acc_before, (int, float)) and isinstance(acc_after, (int, float)):
            if math.isfinite(acc_before) and math.isfinite(acc_after):
                delta = acc_after - acc_before
        delta_str = f"{delta:+.3f}" if math.isfinite(delta) else "NA"
        delta_post = math.nan
        if isinstance(acc_post, (int, float)) and isinstance(acc_after, (int, float)):
            if math.isfinite(acc_post) and math.isfinite(acc_after):
                delta_post = acc_post - acc_after
        delta_post_str = f"{delta_post:+.3f}" if math.isfinite(delta_post) else "NA"
        if summary.get("postprocess_available"):
            postprocess_state = "applied" if summary.get("postprocess_applied") else "evaluated"
        else:
            postprocess_state = "unavailable"
        print(
            f"[final] {file_name}: before={_format_accuracy(acc_before)} after={_format_accuracy(acc_after)} "
            f"post={_format_accuracy(acc_post)} Δassoc={delta_str} Δpost={delta_post_str} "
            f"samples={valid_samples} postprocess={postprocess_state}"
        )
        rule_summary = summary.get("rule_summary") or {}
        if not rule_summary:
            print("    - No rule adjustments applied")
        else:
            for rule_name in sorted(rule_summary.keys()):
                stats = rule_summary[rule_name]
                total = stats.get('total', 0)
                corrected = stats.get('corrected', 0)
                harmed = stats.get('harmed', 0)
                print(
                    f"    - {rule_name}: total={total}, corrected={corrected}, harmed={harmed}"
                )

    total_valid = sum(int(summary.get("valid_samples", 0) or 0) for summary in file_summaries)
    total_correct_before = sum(int(summary.get("correct_before", 0) or 0) for summary in file_summaries)
    total_correct_after = sum(int(summary.get("correct_after", 0) or 0) for summary in file_summaries)
    total_correct_post = sum(int(summary.get("correct_postprocess", 0) or 0) for summary in file_summaries)

    print("\n===== Overall Accuracy Summary =====")
    if total_valid > 0:
        overall_before = total_correct_before / total_valid if total_valid else math.nan
        overall_after = total_correct_after / total_valid if total_valid else math.nan
        overall_post = total_correct_post / total_valid if total_valid else math.nan
        delta = overall_after - overall_before if math.isfinite(overall_after) and math.isfinite(overall_before) else math.nan
        delta_post = overall_post - overall_after if math.isfinite(overall_post) and math.isfinite(overall_after) else math.nan
        delta_str = f"{delta:+.3f}" if math.isfinite(delta) else "NA"
        delta_post_str = f"{delta_post:+.3f}" if math.isfinite(delta_post) else "NA"
        print(
            f"[final] Weighted accuracy before={_format_accuracy(overall_before)} "
            f"after={_format_accuracy(overall_after)} post={_format_accuracy(overall_post)} "
            f"Δassoc={delta_str} Δpost={delta_post_str} (samples={total_valid})"
        )
    else:
        print("[final] No ground truth available to compute overall accuracy.")

    aggregated_rules: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "corrected": 0, "harmed": 0})
    rule_file_counts: dict[str, int] = defaultdict(int)
    for summary in file_summaries:
        rule_summary = summary.get("rule_summary") or {}
        if not rule_summary:
            continue
        for rule_name, stats in rule_summary.items():
            agg = aggregated_rules[rule_name]
            agg["total"] += int(stats.get('total', 0) or 0)
            agg["corrected"] += int(stats.get('corrected', 0) or 0)
            agg["harmed"] += int(stats.get('harmed', 0) or 0)
            rule_file_counts[rule_name] += 1

    if aggregated_rules:
        print("\n===== Aggregate Rule Statistics =====")
        for rule_name in sorted(aggregated_rules.keys()):
            agg = aggregated_rules[rule_name]
            file_count = rule_file_counts.get(rule_name, 0) or 0
            avg_per_file = agg['total'] / file_count if file_count else 0.0
            print(
                f"[final] {rule_name}: total={agg['total']}, corrected={agg['corrected']}, harmed={agg['harmed']}, "
                f"files={file_count}, avg_per_file={avg_per_file:.2f}"
            )
    else:
        print("\n===== Aggregate Rule Statistics =====")
        print("[final] No rules were applied across the processed files.")


def analyze_fp_corrections(name: str, report: dict[str, object], truths: np.ndarray | None):
    if truths is None or getattr(truths, "size", 0) == 0:
        print(f"[{name}] FP analysis skipped (no ground truth).")
        return

    pre_preds = np.asarray(report.get("pre_preds", []), dtype=int)
    post_preds = np.asarray(report.get("post_preds", []), dtype=int)
    truths_arr = np.asarray(truths, dtype=int)
    length = min(len(pre_preds), len(post_preds), len(truths_arr))
    pre_preds = pre_preds[:length]
    post_preds = post_preds[:length]
    truths_arr = truths_arr[:length]

    pre_correct = pre_preds == truths_arr
    post_correct = post_preds == truths_arr
    total_fp = int((~pre_correct).sum())
    corrected_fp = int((~pre_correct & post_correct).sum())
    harmed_tp = int((pre_correct & ~post_correct).sum())

    print(
        f"[{name}] FP count {total_fp}, corrected {corrected_fp}, TP harmed {harmed_tp}"
    )

    corrected_probs: list[float] = []
    harmed_probs: list[float] = []
    for entry in report.get("changes", []):
        truth_stage = entry.get("truth_stage")
        if truth_stage is None:
            continue
        original_correct = entry.get("original_correct")
        adjusted_correct = entry.get("adjusted_correct")
        max_prob_val = entry.get("max_prob")
        try:
            max_prob_val = float(max_prob_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(max_prob_val):
            continue
        if original_correct is False and adjusted_correct is True:
            corrected_probs.append(max_prob_val)
        if original_correct is True and adjusted_correct is False:
            harmed_probs.append(max_prob_val)

    if not corrected_probs:
        print(f"[{name}] No FP corrections achieved by association rules.")
        return

    min_needed = max(corrected_probs)
    print(
        f"[{name}] Corrected FP confidence range: min={min(corrected_probs):.2f}, max={min_needed:.2f}"
    )

    if not harmed_probs:
        print(
            f"[{name}] TPs unaffected by current rules; any threshold > {min_needed:.2f} retains these corrections."
        )
        return

    safe_cap = min(harmed_probs)
    print(
        f"[{name}] TP flips occur for epochs with confidence up to {safe_cap:.2f}."
    )
    if min_needed < safe_cap:
        print(
            f"[{name}] Set association confidence threshold between >{min_needed:.2f} and <= {safe_cap:.2f} to correct FPs while protecting TPs."
        )
    else:
        print(
            f"[{name}] No single threshold separates corrected FPs (>= {min_needed:.2f}) from harmed TPs (<= {safe_cap:.2f}); further rule tuning required."
        )


def report_n1_n2_confusions(
    name: str,
    pre_preds: np.ndarray,
    post_preds: np.ndarray,
    probs: np.ndarray,
    truths: np.ndarray | None,
    change_log: list[dict[str, object]],
    *,
    stage_offset_sec: float,
    micro_intervals,
    arousal_intervals,
):
    if truths is None or getattr(truths, "size", 0) == 0:
        print(f"[{name}] N1/N2 confusion analysis skipped (no ground truth).")
        return

    truths_arr = np.asarray(truths, dtype=int)
    length = min(len(pre_preds), len(post_preds), len(truths_arr), len(probs))
    if length == 0:
        print(f"[{name}] N1/N2 confusion analysis skipped (no data).")
        return

    pre_preds = np.asarray(pre_preds[:length], dtype=int)
    post_preds = np.asarray(post_preds[:length], dtype=int)
    probs = np.asarray(probs[:length], dtype=float)
    truths_arr = truths_arr[:length]

    change_lookup = {int(entry.get("epoch", -1)): entry for entry in change_log}

    def presence_label(front: bool, back: bool) -> str:
        if front and back:
            return "front+back"
        if front:
            return "front"
        if back:
            return "back"
        return "none"

    def truth_label(index: int) -> str:
        if truths is None or index < 0 or index >= len(truths):
            return "NA"
        return stage_name(int(truths[index]))

    print(f"[{name}] N1/N2 confusion details:")
    found = False
    for idx in range(length):
        pred_stage = int(pre_preds[idx])
        truth_stage = int(truths_arr[idx])
        if not ((pred_stage == 2 and truth_stage == 3) or (pred_stage == 3 and truth_stage == 2)):
            continue

        found = True
        post_stage = int(post_preds[idx])
        prob_row = probs[idx]
        max_prob = float(prob_row.max()) if prob_row.size else float("nan")
        pred_prob = float(prob_row[pred_stage]) if pred_stage < prob_row.size else float("nan")
        n1_prob = float(prob_row[2]) if prob_row.size > 2 else float("nan")
        n2_prob = float(prob_row[3]) if prob_row.size > 3 else float("nan")

        epoch_start = stage_offset_sec + idx * EPOCH_DURATION_SEC
        curr_front_micro = interval_has_overlap(micro_intervals, epoch_start, epoch_start + HALF_EPOCH_SEC)
        curr_back_micro = interval_has_overlap(micro_intervals, epoch_start + HALF_EPOCH_SEC, epoch_start + EPOCH_DURATION_SEC)
        curr_front_arousal = interval_has_overlap(arousal_intervals, epoch_start, epoch_start + HALF_EPOCH_SEC)
        curr_back_arousal = interval_has_overlap(arousal_intervals, epoch_start + HALF_EPOCH_SEC, epoch_start + EPOCH_DURATION_SEC)

        prev_epoch_start = epoch_start - EPOCH_DURATION_SEC
        prev_front_micro = interval_has_overlap(micro_intervals, prev_epoch_start, prev_epoch_start + HALF_EPOCH_SEC)
        prev_back_micro = interval_has_overlap(micro_intervals, prev_epoch_start + HALF_EPOCH_SEC, prev_epoch_start + EPOCH_DURATION_SEC)
        prev_front_arousal = interval_has_overlap(arousal_intervals, prev_epoch_start, prev_epoch_start + HALF_EPOCH_SEC)
        prev_back_arousal = interval_has_overlap(arousal_intervals, prev_epoch_start + HALF_EPOCH_SEC, prev_epoch_start + EPOCH_DURATION_SEC)

        applied_entry = change_lookup.get(idx)
        if post_stage == truth_stage:
            status = "corrected"
        elif applied_entry is not None:
            status = f"changed_to_{stage_name(post_stage)}"
        else:
            if max_prob >= HIGH_CONF_NEIGHBOR_THRESHOLD:
                status = "skipped_high_confidence"
            else:
                status = "no_rule_triggered"

        reason = applied_entry.get("reason") if applied_entry is not None else ""
        reason = reason.strip()
        prev_truth = truth_label(idx - 1)
        next_truth = truth_label(idx + 1)
        if idx + 1 < length:
            simple_stage_val = int(pre_preds[idx + 1])
        else:
            simple_stage_val = int(pre_preds[idx])
        simple_stage_name = stage_name(simple_stage_val)
        simple_result = "correct" if simple_stage_val == truth_stage else "wrong"

        detail_parts = [
            f"max={max_prob:.2f}",
            f"pred_prob={pred_prob:.2f}",
            f"n1={n1_prob:.2f}",
            f"n2={n2_prob:.2f}",
            f"prev_truth={prev_truth}",
            f"next_truth={next_truth}",
            f"curr_micro={presence_label(curr_front_micro, curr_back_micro)}",
            f"curr_arousal={presence_label(curr_front_arousal, curr_back_arousal)}",
            f"prev_micro={presence_label(prev_front_micro, prev_back_micro)}",
            f"prev_arousal={presence_label(prev_front_arousal, prev_back_arousal)}",
            f"simple_next={simple_stage_name}({simple_result})",
        ]
        if reason:
            detail_parts.append(f"reason={reason}")
        detail_str = " ".join(detail_parts)

        print(
            f"  Epoch {idx:04d} {stage_name(pred_stage)}->{stage_name(truth_stage)} -> {stage_name(post_stage)} | {detail_str} status={status}"
        )

    if not found:
        print(f"[{name}] No N1/N2 confusion false positives detected.")



def _process_single_file(edf_path: Path, cli_args):
    sleep_label_path = build_sleep_label_path(edf_path)
    sleep_labels = None
    start_time_str = None
    if sleep_label_path.exists():
        sleep_labels, start_time_str = load_sleep_stage(str(sleep_label_path))
    else:
        print(f"Warning: ground truth not found for {edf_path.name}; proceeding without labels.")

    manual_start_time = getattr(cli_args, "start_time", None)
    if manual_start_time:
        start_time_str = manual_start_time

    start_dt = parse_timestamp(start_time_str) if start_time_str else None
    # start_dt = None
    ns = build_base_namespace(cli_args, edf_path, start_time_str)

    requested_micro_types = [event_type.lower() for event_type in cli_args.micro_event_types]
    cache_path = prediction_cache_path(cli_args.output_dir, edf_path)
    cache_data = None
    if cache_path.exists():
        try:
            cache_data = load_prediction_cache(cache_path)
            if cache_data.get('version') != CACHE_VERSION:
                print(
                    f"{edf_path.name}: cached pre-predictions have incompatible version; ignoring {cache_path}"
                )
                cache_data = None
            else:
                cache_types = cache_data.get('micro_event_types')
                if cache_types is None:
                    print(
                        f"{edf_path.name}: cached data missing micro event metadata; ignoring {cache_path}"
                    )
                    cache_data = None
                elif sorted(cache_types) != sorted(requested_micro_types):
                    print(
                        f"{edf_path.name}: cached micro event types {cache_types}"
                        f" differ from requested {requested_micro_types}; ignoring cache"
                    )
                    cache_data = None
                else:
                    print(f"{edf_path.name}: loaded cached pre-predictions from {cache_path}")
        except Exception as exc:
            print(f"Warning: failed to load cached pre-predictions for {edf_path.name}: {exc}")
            cache_data = None

    kcomplex_requested = "kcomplex" in requested_micro_types
    cache_kcomplex_version = cache_data.get('kcomplex_postprocess_version', 0) if cache_data else 0
    micro_cache_available = bool(cache_data and cache_data.get('micro_event_raw'))
    needs_kcomplex_refresh = bool(
        cache_data and kcomplex_requested and cache_kcomplex_version < KCOMPLEX_POSTPROCESS_VERSION
    )
    if needs_kcomplex_refresh:
        print(
            f"{edf_path.name}: cached K-complex events built with older scheme; regenerating (v{KCOMPLEX_POSTPROCESS_VERSION})"
        )
    need_micro_predictions = cache_data is None or not micro_cache_available or needs_kcomplex_refresh
    cache_needs_update = cache_data is None or need_micro_predictions

    if sleep_labels is None and cache_data:
        cached_truths = cache_data.get('sleep_truths')
        if cached_truths is not None:
            sleep_labels = np.asarray(cached_truths, dtype=int).tolist()

    measurement_start = deserialize_datetime(cache_data.get('measurement_start')) if cache_data else None

    if measurement_start is None:
        raw, _ = edf_io.load(
            str(edf_path),
            preload=True,
            resample=False,
            preset="STAGENET",
            exclude=True,
            missing_ch='skip',
        )
        meas_date = raw.info.get("meas_date")
        raw.close()
        if meas_date is None:
            raise RuntimeError(f"Missing measurement date in EDF header: {edf_path}")
        measurement_start = meas_date.replace(tzinfo=None)
    else:
        print(f"{edf_path.name}: using cached measurement metadata")

    arousal_label_path = build_arousal_label_path(edf_path)
    has_arousal_labels = arousal_label_path.exists()
    arousal_truth_intervals: list[tuple[float, float]] = []
    if has_arousal_labels:
        try:
            arousal_truth_intervals = load_arousal_truth_intervals(arousal_label_path, measurement_start)
        except Exception as exc:
            print(f"Warning: failed to load arousal labels for {edf_path.name}: {exc}")
            arousal_truth_intervals = []

    if cache_data and 'sleep_preds' in cache_data and 'sleep_probs' in cache_data:
        sleep_preds = np.asarray(cache_data.get('sleep_preds'), dtype=int)
        sleep_probs = np.asarray(cache_data.get('sleep_probs'), dtype=float)
    else:
        sleep_preds, sleep_probs = pred_sleep_stage(ns, postprocess=False)

    if cache_data and 'arousal_events' in cache_data:
        arousal_events = []
        for entry in cache_data.get('arousal_events', []):
            parsed = normalize_arousal_event_entry(entry)
            if parsed is None:
                continue
            arousal_events.append(parsed)
    else:
        raw_events = pred_arousal(ns) or []
        arousal_events = [entry for entry in raw_events]
    arousal_intervals = arousal_events_to_intervals(arousal_events)

    truths = sleep_labels if sleep_labels is not None else None
    preds_trim, probs_trim, truths_trim = align_lengths(sleep_preds, sleep_probs, truths)

    if start_dt is not None:
        stage_offset_sec = (start_dt - measurement_start).total_seconds()
    else:
        stage_offset_sec = 0.0

    micro_event_counts: dict[str, int] = {}
    micro_dataset_start = deserialize_datetime(cache_data.get('micro_dataset_start')) if cache_data else None
    raw_micro_events: dict[str, dict[str, np.ndarray]] = {}

    if need_micro_predictions:
        for event_type in cli_args.micro_event_types:
            ns.event_type = event_type
            th_mul = 1.0
            preds_by_channel, dataset = pred_micro_event(ns, th_mul=th_mul)
            if micro_dataset_start is None:
                micro_dataset_start = dataset.get_start_time()
            event_key = event_type.lower()
            filtered = ensure_channel_event_map(preds_by_channel)
            if event_key == "kcomplex":
                try:
                    filtered, kcomp_stats = postprocess_kcomplex_events(
                        filtered,
                        dataset,
                        page_duration=cli_args.page_duration,
                        fs_raw=int(getattr(dataset, 'fs', cli_args.fs)),
                    )
                    for channel, info in kcomp_stats.items():
                        total = info.get('input_events', 0)
                        kept = info.get('validated_events', 0)
                        rejected = info.get('rejected_events', 0)
                        print(
                            f"{edf_path.name}: K-complex {channel} kept {kept}/{total} events (rejected {rejected})"
                        )
                except Exception as exc:
                    print(f"Warning: failed to postprocess K-complex events for {edf_path.name}: {exc}")
            raw_micro_events[event_key] = filtered
    elif cache_data:
        raw_micro_events = clone_micro_event_map(cache_data.get('micro_event_raw'))

    for event_key in requested_micro_types:
        raw_micro_events.setdefault(event_key, {})

    micro_event_results = clone_micro_event_map(raw_micro_events)

    if micro_dataset_start is not None:
        micro_offset_sec = (micro_dataset_start - measurement_start).total_seconds()
    else:
        micro_offset_sec = stage_offset_sec

    if cli_args.filter_micro_events_by_stage:
        micro_event_results_before = {
            event_type: {ch: np.asarray(arr, dtype=int) for ch, arr in channel_map.items()}
            for event_type, channel_map in micro_event_results.items()
        }
        micro_event_counts_before = {
            event_key: count_micro_event_segments(channel_map)
            for event_key, channel_map in micro_event_results_before.items()
        }

        micro_event_results = filter_micro_events_by_stage_confidence(
            micro_event_results,
            sleep_probs,
            micro_offset_sec,
            stage_offset_sec,
            confidence_threshold=cli_args.high_conf_stage_threshold,
        )

        micro_event_counts = {
            event_key: count_micro_event_segments(channel_map)
            for event_key, channel_map in micro_event_results.items()
        }

        for event_key in micro_event_counts:
            before_count = micro_event_counts_before.get(event_key, 0)
            after_count = micro_event_counts[event_key]
            filtered_count = before_count - after_count
            # if filtered_count > 0:
            #     print(
            #         f"{edf_path.name}: filtered {filtered_count} {event_key.upper()} events in high-confidence REM/Wake/N3 "
            #         f"(threshold={cli_args.high_conf_stage_threshold:.2f}), {after_count} remaining"
            #     )
    else:
        micro_event_counts = {
            event_key: count_micro_event_segments(channel_map)
            for event_key, channel_map in micro_event_results.items()
        }

    if cli_args.filter_micro_overlap_arousal and arousal_intervals:
        counts_before_arousal = dict(micro_event_counts)
        micro_event_results = remove_micro_events_overlapping_intervals(
            micro_event_results,
            micro_offset_sec,
            arousal_intervals,
            target_event_types={"kcomplex", "spindle"},
        )
        micro_event_counts = {
            event_key: count_micro_event_segments(channel_map)
            for event_key, channel_map in micro_event_results.items()
        }
        for event_key in micro_event_counts:
            before_cnt = counts_before_arousal.get(event_key, 0)
            after_cnt = micro_event_counts[event_key]
            removed_cnt = before_cnt - after_cnt
            # if removed_cnt > 0:
            #     print(
            #         f"{edf_path.name}: removed {removed_cnt} {event_key.upper()} events overlapping arousal, {after_cnt} remaining"
            #     )

    micro_intervals = collect_micro_event_intervals(micro_event_results, micro_offset_sec)
    micro_lookup = convert_micro_events_by_type(micro_event_results, micro_offset_sec)
    # if micro_event_counts:
    #     for event_key, total_count in micro_event_counts.items():
    #         print(
    #             f"{edf_path.name}: detected {total_count} {event_key.upper()} events after filtering"
    #         )

    eog_intervals: list[tuple[float, float]] = []
    eog_event_records: list[EOGEvent] = []
    eog_stats: dict[str, object] = {}
    eog_fs = float(EOG_DETECTION_CONFIG.get('fs', 50.0))
    if cache_data and 'eog_events' in cache_data:
        eog_event_records = list(cache_data.get('eog_events') or [])
        eog_stats = cache_data.get('eog_stats', {}) or {}
        eog_fs = cache_data.get('eog_fs', eog_fs)
        if eog_event_records:
            eog_intervals = eog_events_to_intervals(eog_event_records, eog_fs)
        else:
            eog_intervals = []
        total_events = eog_stats.get('total_events', len(eog_event_records))
        mirror_stats = eog_stats.get('mirror', {}) if isinstance(eog_stats, dict) else {}
        score_mean = mirror_stats.get('score_mean')
        score_str = f"{score_mean:.2f}" if isinstance(score_mean, (int, float)) else "nan"
        print(
            f"{edf_path.name}: loaded {total_events} cached EOG events (mean score={score_str})"
        )
    else:
        try:
            eog_events, eog_stats, eog_fs = predict_eog_events(
                edf_path,
                stage_offset_sec,
                preds_trim,
                probs_trim,
                config=EOG_DETECTION_CONFIG,
            )
            eog_intervals = eog_events_to_intervals(eog_events, eog_fs)
            eog_event_records = list(eog_events)
            if eog_stats.get('total_events'):
                mirror_stats = eog_stats.get('mirror', {})
                score_mean = mirror_stats.get('score_mean')
                score_str = f"{score_mean:.2f}" if score_mean is not None else "nan"
                # print(
                #     f"{edf_path.name}: predicted {eog_stats['total_events']} EOG events (mean score={score_str})"
                # )
        except Exception as exc:
            print(f"Warning: failed to predict EOG events for {edf_path.name}: {exc}")

    low_chin_intervals: list[tuple[float, float]] = []
    low_chin_events: list[LowChinEvent] = []
    lct_stats: dict[str, object] = {}
    lct_fs = float(LCT_DETECTION_CONFIG.get('fs', 50.0))
    if cache_data and 'low_chin_events' in cache_data:
        low_chin_events = list(cache_data.get('low_chin_events') or [])
        lct_stats = cache_data.get('low_chin_stats', {}) or {}
        lct_fs = cache_data.get('low_chin_fs', lct_fs)
        low_chin_intervals = low_chin_events_to_intervals(low_chin_events)
        threshold = lct_stats.get('threshold_uv')
        if threshold is not None:
            print(
                f"{edf_path.name}: (cached) low chin tone threshold={float(threshold):.3f}µV, "
                f"events={lct_stats.get('low_event_count', 0)}"
            )
    else:
        try:
            low_events, lct_stats, lct_fs = predict_low_chin_events(
                edf_path,
                stage_offset_sec,
                preds_trim,
                probs_trim,
                config=LCT_DETECTION_CONFIG,
            )
            low_chin_intervals = low_chin_events_to_intervals(low_events)
            low_chin_events = list(low_events)
            threshold = lct_stats.get('threshold_uv')
            # if threshold is not None:
            #     print(
            #         f"{edf_path.name}: low chin tone threshold={float(threshold):.3f}µV, "
            #         f"events={lct_stats.get('low_event_count', 0)}"
            #     )
        except Exception as exc:
            print(f"Warning: failed to predict low chin tone for {edf_path.name}: {exc}")

    if cache_needs_update:
        kcomp_version_to_store = (
            KCOMPLEX_POSTPROCESS_VERSION if kcomplex_requested else cache_kcomplex_version
        )
        payload = {
            'version': CACHE_VERSION,
            'measurement_start': serialize_datetime(measurement_start),
            'micro_dataset_start': serialize_datetime(micro_dataset_start),
            'micro_event_types': requested_micro_types,
            'sleep_preds': np.asarray(sleep_preds, dtype=int),
            'sleep_probs': np.asarray(sleep_probs, dtype=float),
            'arousal_events': [
                (float(onset), float(duration), float(confidence))
                for onset, duration, confidence in iter_arousal_events(arousal_events)
            ],
            'micro_event_raw': clone_micro_event_map(raw_micro_events),
            'eog_events': list(eog_event_records),
            'eog_stats': eog_stats,
            'eog_fs': eog_fs,
            'low_chin_events': list(low_chin_events),
            'low_chin_stats': lct_stats,
            'low_chin_fs': lct_fs,
            'kcomplex_postprocess_version': kcomp_version_to_store,
        }
        # try:
        #     save_prediction_cache(cache_path, payload)
        #     print(f"{edf_path.name}: saved pre-predictions to {cache_path}")
        # except Exception as exc:
        #     print(f"Warning: failed to save pre-predictions for {edf_path.name}: {exc}")

    base_preds = preds_trim.copy()

    adjusted_preds, change_log, rule_lookup = apply_association_rules(
        base_preds,
        probs_trim,
        stage_offset_sec=stage_offset_sec,
        micro_lookup=micro_lookup,
        arousal_intervals=arousal_intervals,
        eog_intervals=eog_intervals,
        low_chin_intervals=low_chin_intervals,
        truths=truths_trim,
        cascade_rule_updates=cli_args.cascade_rule_updates,
    )

    accuracy_before = compute_accuracy(base_preds, truths_trim)
    accuracy_after = compute_accuracy(adjusted_preds, truths_trim)
    stage_acc_before = per_stage_accuracy(base_preds, truths_trim)
    stage_acc_after = per_stage_accuracy(adjusted_preds, truths_trim)

    conf_before = None
    conf_after = None
    preds_eval_before, truths_eval_before = filtered_preds_truths(base_preds, truths_trim)
    preds_eval_after, truths_eval_after = filtered_preds_truths(adjusted_preds, truths_trim)
    if truths_eval_before.size:
        conf_before = confusion_matrix(
            truths_eval_before,
            preds_eval_before,
            labels=list(STAGE_ID_TO_NAME.keys()),
        )
    if truths_eval_after.size:
        conf_after = confusion_matrix(
            truths_eval_after,
            preds_eval_after,
            labels=list(STAGE_ID_TO_NAME.keys()),
        )

    truths_arr_for_counts = None if truths_trim is None else np.asarray(truths_trim, dtype=int)
    valid_sample_count = 0
    correct_before_count = 0
    correct_after_count = 0
    valid_mask: np.ndarray | None = None
    if truths_arr_for_counts is not None and truths_arr_for_counts.size:
        valid_mask = truths_arr_for_counts != -1
        valid_sample_count = int(valid_mask.sum())
        if valid_sample_count:
            base_arr = np.asarray(base_preds, dtype=int)[:truths_arr_for_counts.size]
            adjusted_arr = np.asarray(adjusted_preds, dtype=int)[:truths_arr_for_counts.size]
            correct_before_count = int((base_arr[valid_mask] == truths_arr_for_counts[valid_mask]).sum())
            correct_after_count = int((adjusted_arr[valid_mask] == truths_arr_for_counts[valid_mask]).sum())

    rule_summary = summarize_rule_effects(change_log)

    report = {
        "name": "association",
        "pre_preds": base_preds,
        "post_preds": adjusted_preds,
        "changes": change_log,
        "accuracy_before": accuracy_before,
        "accuracy_after": accuracy_after,
        "conf_before": conf_before,
        "conf_after": conf_after,
    }

    delta = accuracy_after - accuracy_before if not math.isnan(accuracy_after) else math.nan
    # print(
    #     f"[association] accuracy before: {accuracy_before:.3f}, after: {accuracy_after:.3f}, Δ={delta:+.3f}"
    # )
    # if stage_acc_after:
    #     print("[association] per-stage accuracy (before -> after):")
    #     for stage in STAGE_ID_TO_NAME:
    #         before_val = stage_acc_before.get(stage)
    #         after_val = stage_acc_after.get(stage)
    #         if before_val is None and after_val is None:
    #             continue
    #         before_str = f"{before_val:.3f}" if before_val is not None else "NA"
    #         after_str = f"{after_val:.3f}" if after_val is not None else "NA"
    #         delta_stage = (
    #             after_val - before_val
    #             if before_val is not None and after_val is not None
    #             else math.nan
    #         )
    #         delta_str = f"{delta_stage:+.3f}" if math.isfinite(delta_stage) else "NA"
    #         print(
    #             f"  Stage {stage_name(stage)}: {before_str} -> {after_str} (Δ={delta_str})"
    #         )

    preds_trim = np.asarray(adjusted_preds, dtype=int)
    rule_suffix_map = build_rule_suffix_map(base_preds, preds_trim, rule_lookup)

    postprocess_available = False
    postprocess_preds = preds_trim
    accuracy_postprocess = accuracy_after
    correct_postprocess_count = correct_after_count
    if preds_trim.size:
        try:
            candidate = run_postprocess(preds_trim.copy(), 7)
        except Exception as exc:
            print(f"Warning: failed to run final postprocess for {edf_path.name}: {exc}")
        else:
            candidate = np.asarray(candidate, dtype=int)
            if candidate.size != preds_trim.size:
                print(
                    f"Warning: final postprocess length mismatch for {edf_path.name} "
                    f"(expected {preds_trim.size}, got {candidate.size}); skipping postprocess stage."
                )
            else:
                postprocess_available = True
                postprocess_preds = candidate
                accuracy_postprocess = (
                    compute_accuracy(postprocess_preds, truths_trim)
                    if truths_trim is not None
                    else math.nan
                )
                if (
                    truths_arr_for_counts is not None
                    and truths_arr_for_counts.size
                    and valid_mask is not None
                ):
                    post_arr = np.asarray(postprocess_preds, dtype=int)[:truths_arr_for_counts.size]
                    truth_slice = truths_arr_for_counts[:post_arr.size]
                    mask_slice = valid_mask[:post_arr.size]
                    correct_postprocess_count = int((post_arr[mask_slice] == truth_slice[mask_slice]).sum())

    postprocess_applied = bool(postprocess_available and cli_args.final_postprocess)
    final_preds_for_accuracy = postprocess_preds if postprocess_applied else preds_trim

    arousal_f1_value = math.nan
    if has_arousal_labels:
        arousal_fs = max(int(cli_args.fs), 1)
        stage_eval_end_sec = stage_offset_sec + preds_trim.size * EPOCH_DURATION_SEC
        pred_bounds = [
            onset + duration
            for onset, duration, _ in iter_arousal_events(arousal_events)
        ]
        pred_max_end = max(pred_bounds) if pred_bounds else stage_offset_sec
        truth_max_end = (
            max((float(onset) + float(duration)) for onset, duration in arousal_truth_intervals)
            if arousal_truth_intervals
            else stage_offset_sec
        )
        eval_end_sec = max(stage_eval_end_sec, pred_max_end, truth_max_end)
        if eval_end_sec <= stage_offset_sec and len(sleep_preds):
            eval_end_sec = stage_offset_sec + len(sleep_preds) * EPOCH_DURATION_SEC
        if eval_end_sec <= stage_offset_sec:
            eval_end_sec = stage_offset_sec + 1.0 / arousal_fs
        arousal_f1_value = compute_arousal_f1(
            arousal_events,
            arousal_truth_intervals,
            eval_start_sec=stage_offset_sec,
            eval_end_sec=eval_end_sec,
            fs=arousal_fs,
        )

    sleep_stage_xml = export_sleep_stage_xml(
        edf_path,
        cli_args.output_dir,
        measurement_start,
        stage_offset_sec,
        base_preds,
        preds_trim,
        probs_trim,
        truths_trim,
        rule_suffix_map=rule_suffix_map,
    )
    print(f"{edf_path.name}: exported sleep stage annotations to {sleep_stage_xml}")

    micro_event_xml = export_micro_event_xml(
        edf_path,
        cli_args.output_dir,
        measurement_start,
        micro_offset_sec,
        micro_event_results,
    )
    print(f"{edf_path.name}: exported micro event annotations to {micro_event_xml}")

    eog_xml_path = None
    if cli_args.export_eog_events:
        eog_xml_path = export_eog_xml(
            edf_path,
            cli_args.output_dir,
            measurement_start,
            eog_event_records,
            eog_fs,
        )
        print(f"{edf_path.name}: exported EOG annotations to {eog_xml_path}")
    else:
        print(f"{edf_path.name}: skipping EOG XML export (disabled)")

    low_chin_xml_path = None
    if cli_args.export_lct_events:
        low_chin_xml_path = export_low_chin_xml(
            edf_path,
            cli_args.output_dir,
            measurement_start,
            low_chin_events,
        )
        print(f"{edf_path.name}: exported low chin tone annotations to {low_chin_xml_path}")
    else:
        print(f"{edf_path.name}: skipping low chin tone XML export (disabled)")

    export_paths = {
        "sleep_stage": sleep_stage_xml,
        "micro_event": micro_event_xml,
        "eog": eog_xml_path,
        "low_chin": low_chin_xml_path,
    }

    # if truths_trim is not None and truths_trim.size > 0:
    #     total = int(truths_trim.size)
    #     assoc_correct = int((preds_trim == truths_trim).sum())
    #     assoc_accuracy_display = assoc_correct / total if total else math.nan
    #     print(
    #         f"{edf_path.name}: accuracy after association {assoc_accuracy_display:.3f} "
    #         f"({assoc_correct}/{total})"
    #     )
    #     if postprocess_available:
    #         post_correct = int((postprocess_preds == truths_trim).sum())
    #         post_accuracy_display = post_correct / total if total else math.nan
    #         delta_post = (
    #             post_accuracy_display - assoc_accuracy_display
    #             if math.isfinite(post_accuracy_display) and math.isfinite(assoc_accuracy_display)
    #             else math.nan
    #         )
    #         delta_post_str = f" Δ={delta_post:+.3f}" if math.isfinite(delta_post) else ""
    #         print(
    #             f"{edf_path.name}: accuracy after association+postprocess {post_accuracy_display:.3f} "
    #             f"({post_correct}/{total}){delta_post_str}"
    #         )
    #     final_label = "association+postprocess" if postprocess_applied else "association"
    #     final_correct = int((final_preds_for_accuracy == truths_trim).sum())
    #     final_accuracy_display = final_correct / total if total else math.nan
    #     print(
    #         f"{edf_path.name}: accuracy used for aggregate stats ({final_label}) "
    #         f"{final_accuracy_display:.3f} ({final_correct}/{total})"
    #     )
    # else:
    #     print(f"{edf_path.name}: stage ground truth unavailable; exported predictions only.")

    # if has_arousal_labels and not math.isnan(arousal_f1_value):
    #     print(f"{edf_path.name}: arousal F1 {arousal_f1_value:.3f}")
    # else:
    #     print(f"{edf_path.name}: arousal ground truth unavailable; exported predictions only.")

    summary = {
        "file": edf_path.name,
        "accuracy_before": accuracy_before,
        "accuracy_after": accuracy_after,
        "accuracy_postprocess": accuracy_postprocess,
        "valid_samples": valid_sample_count,
        "correct_before": correct_before_count,
        "correct_after": correct_after_count,
        "correct_postprocess": correct_postprocess_count,
        "postprocess_available": postprocess_available,
        "postprocess_applied": postprocess_applied,
        "rule_summary": rule_summary,
    }

    artifacts = {
        "sleep_stage_preds": np.asarray(preds_trim, dtype=int).copy(),
        "sleep_stage_probs": np.asarray(probs_trim, dtype=float).copy(),
        "sleep_stage_truths": None if truths_trim is None else np.asarray(truths_trim, dtype=int).copy(),
        "base_sleep_preds": np.asarray(base_preds, dtype=int).copy(),
        "postprocess_preds": np.asarray(postprocess_preds, dtype=int).copy(),
        "postprocess_applied": postprocess_applied,
        "micro_event_results": clone_micro_event_map(micro_event_results),
        "micro_event_counts": micro_event_counts,
        "micro_intervals": micro_intervals,
        "micro_offset_sec": micro_offset_sec,
        "arousal_events": list(arousal_events),
        "arousal_intervals": arousal_intervals,
        "arousal_truth_intervals": arousal_truth_intervals,
        "arousal_f1": arousal_f1_value,
        "eog_events": list(eog_event_records),
        "eog_intervals": eog_intervals,
        "eog_fs": eog_fs,
        "low_chin_events": list(low_chin_events),
        "low_chin_intervals": low_chin_intervals,
        "low_chin_stats": lct_stats,
        "stage_offset_sec": stage_offset_sec,
        "measurement_start": measurement_start,
        "rule_changes": change_log,
        "rule_lookup": rule_lookup,
        "export_paths": export_paths,
    }

    return summary, artifacts


def process_file(edf_path: Path, cli_args):
    log_buffer = io.StringIO()
    original_stdout = getattr(sys, "__stdout__", None) or sys.stdout
    tee_stream = StdoutTee(original_stdout, log_buffer)
    log_path = cli_args.output_dir / f"{edf_path.stem}_INTEGRATED.txt"

    def write_log() -> str:
        contents = log_buffer.getvalue()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as log_fp:
            log_fp.write(contents)
        return contents

    summary: dict[str, object] | None = None
    artifacts: dict[str, object] | None = None
    try:
        with contextlib.redirect_stdout(tee_stream):
            summary, artifacts = _process_single_file(edf_path, cli_args)
    except Exception:
        # write_log()
        raise
    else:
        # write_log()
        print(f"{edf_path.name}: saved association log to {log_path}")
        default_summary = {
            "file": edf_path.name,
            "accuracy_before": math.nan,
            "accuracy_after": math.nan,
            "accuracy_postprocess": math.nan,
            "valid_samples": 0,
            "correct_before": 0,
            "correct_after": 0,
            "correct_postprocess": 0,
            "postprocess_available": False,
            "postprocess_applied": False,
            "rule_summary": {},
        }
        result_summary = summary or default_summary
        result_artifacts = artifacts or {}
        result_artifacts.setdefault("log_path", log_path)
        return result_summary, result_artifacts


class IntegrateFinal:

    def __init__(
        self,
        edf_path: str | Path,
        dest_dir: str | Path,
        *,
        start_time: str | datetime | None = None,
        gpu: int = 0,
        seed: int = 0,
        num_channels: int = 9,
        fs: int = 50,
        tag: str = "",
        page_duration: int = 10,
        micro_event_types: list[str] | None = None,
        cascade_rule_updates: bool = True,
        filter_micro_events_by_stage: bool = True,
        filter_micro_overlap_arousal: bool = True,
        export_eog_events: bool = True,
        export_low_chin_events: bool = True,
        final_postprocess: bool = False,
        high_conf_stage_threshold: float = 0.8,
        micro_stage_threshold: float = 0.85,
        arousal_type: str = "spec",
        arousal_version: int = 2,
        th_mul: float = 1.0,
        no_pretrained: bool = False,
        **extra_args,
    ):
        self.edf_path = Path(edf_path)
        self.output_dir = Path(dest_dir)
        self.start_time = self._format_start_time(start_time)
        self.micro_event_types = micro_event_types or ["kcomplex", "spindle"]
        self.overrides = {
            "gpu": gpu,
            "seed": seed,
            "num_channels": num_channels,
            "fs": fs,
            "tag": tag,
            "page_duration": page_duration,
            "micro_event_types": self.micro_event_types,
            "cascade_rule_updates": cascade_rule_updates,
            "filter_micro_events_by_stage": filter_micro_events_by_stage,
            "filter_micro_overlap_arousal": filter_micro_overlap_arousal,
            "export_eog_events": export_eog_events,
            "export_lct_events": export_low_chin_events,
            "final_postprocess": final_postprocess,
            "high_conf_stage_threshold": high_conf_stage_threshold,
            "micro_stage_th": micro_stage_threshold,
            "arousal_type": arousal_type,
            "arousal_version": arousal_version,
            "th_mul": th_mul,
            "no_pretrained": no_pretrained,
        }
        self.overrides.update(extra_args or {})

    @staticmethod
    def _format_start_time(value: str | datetime | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.strftime("%Y-%m-%dT%H:%M:%S.%f")
        text = str(value).strip()
        if not text:
            return None
        normalized = text.replace(" ", "T") if "T" not in text else text
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return text
        return parsed.strftime("%Y-%m-%dT%H:%M:%S.%f")

    def _build_cli_args(self):
        args = parse_args([])
        args.output_dir = self.output_dir
        args.edf_dir = self.edf_path.parent
        if self.start_time:
            args.start_time = self.start_time
        for key, value in self.overrides.items():
            setattr(args, key, value)
        if not getattr(args, "micro_event_types", None):
            args.micro_event_types = self.micro_event_types
        args.filter_micro_from_non_nrem = args.filter_micro_events_by_stage
        args.output_dir.mkdir(parents=True, exist_ok=True)
        return args

    def __call__(self):
        cli_args = self._build_cli_args()
        summary, artifacts = process_file(self.edf_path, cli_args)
        artifacts["cli_args"] = cli_args
        artifacts["edf_path"] = str(self.edf_path)
        return summary, artifacts


def main():
    args = parse_args()
    if not args.edf_dir.exists() or not args.edf_dir.is_dir():
        raise FileNotFoundError(f"EDF directory not found: {args.edf_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    edf_files = sorted(args.edf_dir.glob("*.edf"))
    if not edf_files:
        print(f"No EDF files found in {args.edf_dir}")
        return

    print(f"Found {len(edf_files)} EDF files in {args.edf_dir}")
    file_summaries: list[dict[str, object]] = []
    for edf_path in edf_files:
        summary, _ = process_file(edf_path, args)
        if summary:
            file_summaries.append(summary)
    print_final_summary(file_summaries)
        # try:
        #     process_file(edf_path, args)
        # except Exception as exc:
        #     print(f"Failed to process {edf_path.name}: {exc}")


if __name__ == "__main__":
    main()
