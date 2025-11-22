import os
import sys
import argparse
import contextlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from micro_event.models.crop_models import REDv2Time
from micro_event.models.kcomplex_detector import KComplexDetector
from micro_event.datasets.dataset_hn_pred import SleepEventDatasetEBX
from micro_event.postprocess.postprocessor import merge_and_prune, postprocess_preds
from micro_event.util.tools import save_micro_events_by_channels
from tools.post_process import correct_sleep_stages, integrate_micro_events
from tools.utils import str2bool, load_sleep_stage


BASE_DIR = Path(__file__).resolve().parent
AROUSAL_MODEL_DIR = BASE_DIR / "arousal" / "saved_models"
SLEEP_STAGE_MODEL_DIR = BASE_DIR / "sleep_stage" / "saved_models"
MICRO_EVENT_MODEL_DIR = BASE_DIR / "micro_event" / "saved_models"


@contextlib.contextmanager
def _use_local_package(package_dir: Path, shadow_modules: tuple[str, ...]):
    package_path = str(package_dir)
    inserted = False
    if package_path not in sys.path:
        sys.path.insert(0, package_path)
        inserted = True
    saved = {}
    names_to_clear: list[str] = []
    for name in shadow_modules:
        prefix = f"{name}."
        for module_name in list(sys.modules.keys()):
            if module_name == name or module_name.startswith(prefix):
                if module_name not in saved:
                    saved[module_name] = sys.modules.get(module_name)
                names_to_clear.append(module_name)
    for module_name in names_to_clear:
        sys.modules.pop(module_name, None)
    try:
        yield
    finally:
        if inserted and package_path in sys.path:
            sys.path.remove(package_path)
        for module_name, module in saved.items():
            if module is None:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = module


with _use_local_package(BASE_DIR / "sleep_stage", ("models", "modules", "utils", "ProgNoti", "prep_window_wise")):
    from sleep_stage.SleepFinal import SleepFinal
    from sleep_stage.modules.iofiles import edf as edf_io
    from sleep_stage.utils.post_process import run_postprocess


with _use_local_package(BASE_DIR / "arousal", ("models", "utils", "ProgNoti", "prep_spectrogram", "prep_spectrogram_tech")):
    from arousal.utils.tools import load_edf_file
    from arousal.ArousalFinal import ArousalFinal


EPOCH_DURATION_SEC = 30
MICRO_EVENT_FS = 25  # 200Hz // 8
SAMPLES_PER_EPOCH_25HZ = EPOCH_DURATION_SEC * MICRO_EVENT_FS


def filter_micro_events_by_sleep_stage(micro_events_by_channel, sleep_probs, th_prob=0.85):
    """Keep micro events that occur in epochs confidently scored as N1 or N2."""
    filtered_events = {}
    sleep_probs = np.asarray(sleep_probs)
    n1_n2_probs = sleep_probs[:, 2:4].sum(axis=1)

    for channel, events in micro_events_by_channel.items():
        events = np.asarray(events)
        filtered = np.zeros_like(events)
        n_samples = len(events)

        for epoch_idx, prob in enumerate(n1_n2_probs):
            if prob < th_prob:
                continue
            start_idx = epoch_idx * SAMPLES_PER_EPOCH_25HZ
            end_idx = min((epoch_idx + 1) * SAMPLES_PER_EPOCH_25HZ, n_samples)
            if start_idx < n_samples:
                filtered[start_idx:end_idx] = events[start_idx:end_idx]

        filtered_events[channel] = filtered

    return filtered_events



def evaluate_model(model, val_loader, device, th=0.1557, max_len_sec=5, min_len_sec=0.5):
    model.eval()
    all_probs = {}

    with torch.no_grad():
        for X, info in val_loader:
            X = X.to(device)
            logits = model(X)
            if logits.ndim > 2:
                logits = logits.squeeze(1)

            probs = torch.softmax(logits, dim=-1)[..., 1]
            channel_names = info[1] if isinstance(info, (list, tuple)) else ['default'] * X.size(0)

            for idx in range(X.size(0)):
                ch_name = channel_names[idx]
                all_probs.setdefault(ch_name, []).append(probs[idx].cpu())

    for ch_name, prob_chunks in all_probs.items():
        all_probs[ch_name] = torch.cat(prob_chunks, dim=0).numpy().reshape(-1)

    all_preds = {}
    for ch_name, probs in all_probs.items():
        binary = (probs > th).astype(int)
        all_preds[ch_name] = merge_and_prune(
            binary,
            fs=MICRO_EVENT_FS,
            max_len_sec=max_len_sec,
            min_len_sec=min_len_sec,
            merge_th=0.1,
        )

    return all_preds


def pred_arousal(args):
    edf = load_edf_file(
        path=args.edf,
        preload=True,
        resample=50,
        preset="STAGENET",
        exclude=True,
        missing_ch='raise',
    )

    base_time = edf.info['meas_date'].replace(tzinfo=None)
    start_time = base_time if args.start_time is None else datetime.strptime(
        args.start_time, "%Y-%m-%dT%H:%M:%S.%f"
    ).replace(tzinfo=None)

    sid_map = {
        'F3-': 'F3_2', 'F4-': 'F4_1', 'C3-': 'C3_2', 'C4-': 'C4_1', 'O1-': 'O1_2', 'O2-': 'O2_1',
        'LOC': 'LOC', 'ROC': 'ROC', 'EMG': 'CHIN',
    }
    data = edf.get_data()
    sigs = {}
    for idx, name in enumerate(edf.ch_names):
        if name in sid_map:
            sigs[sid_map[name]] = data[idx]
        else:
            sigs[sid_map[name[:3]]] = data[idx]

    detector = ArousalFinal(
        sigs,
        base_time,
        start_time=start_time,
        gpu=args.gpu,
        seed=args.seed,
        num_channels=args.num_channels,
        fs=args.fs,
        type=args.type,
        ver=args.ver,
        tag=args.tag,
    )

    pretrained_dir = str(AROUSAL_MODEL_DIR)
    return detector(pretrained_dir)


def pred_sleep_stage(args, postprocess=True):
    if not (args.edf or args.dest):
        print('Arguments "--edf" or "--dest" required!!!')
        os._exit(1)

    edf, _ = edf_io.load(
        path=args.edf,
        preload=True,
        resample=50,
        preset="STAGENET",
        exclude=True,
        missing_ch='skip',
    )

    base_time = edf.info['meas_date'].replace(tzinfo=None)
    start_time = base_time if args.start_time is None else datetime.strptime(
        args.start_time, "%Y-%m-%dT%H:%M:%S.%f"
    ).replace(tzinfo=None)

    sid_map = {
        'F3-': 'F3_2', 'F4-': 'F4_1', 'C3-': 'C3_2', 'C4-': 'C4_1', 'O1-': 'O1_2', 'O2-': 'O2_1',
        'LOC': 'LOC', 'ROC': 'ROC', 'EMG': 'CHIN',
    }
    data = edf.get_data()
    sigs = {}
    for idx, name in enumerate(edf.ch_names):
        if name in sid_map:
            sigs[sid_map[name]] = data[idx]
        else:
            sigs[sid_map[name[:3]]] = data[idx]

    # Make EMG missing
    # sigs['CHIN'] = np.zeros_like(sigs['CHIN'])
    
    detector = SleepFinal(
        sigs,
        base_time,
        start_time=start_time,
        model='resnet18',
        gpu=args.gpu,
        seed=42,
        num_channels=9,
        fs=50,
        nofill=True,
        tag=args.tag,
    )

    pretrained_dir = str(SLEEP_STAGE_MODEL_DIR)
    return detector(pretrained_dir, postprocess=postprocess)


def pred_micro_event(args, th_mul=1.3, postprocess=True):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    if args.start_time:
        start_time = datetime.strptime(args.start_time, "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=None)
    else:
        start_time = None

    dataset = SleepEventDatasetEBX(
        [args.edf],
        start_times=[start_time],
        page_duration=args.page_duration,
    )
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    model = REDv2Time(in_channels=1).to(device)
    # model = KComplexDetector(in_channels=1)
    model.to(device)
    save_dir = str(MICRO_EVENT_MODEL_DIR)

    if type(model) is KComplexDetector:
        pretrained_path = "/home/honeynaps/data/shared/integrate_shared/micro_event/saved_models/KC_improved_improved_ep167_f10.4690_th0.2377.pth"
        th = 0.2377
        max_len_sec, min_len_sec = 5, 0.5
    else:
        if args.event_type == 'kcomplex':
            pretrained_path = f'/home/honeynaps/data/shared/integrate_shared/micro_event/saved_models/HN_kcomplex_ep012_f10.4473_newall_th0.2433.pth'
            th, max_len_sec, min_len_sec = 0.1557, 5, 0.5
        else:
            pretrained_path = f'/home/honeynaps/data/shared/integrate_shared/micro_event/saved_models/HN_spindle_ep006_f10.5243_newall_th0.2657.pth'
            th, max_len_sec, min_len_sec = 0.2725, 3, 0.5


    th *= th_mul
    if args.pretrained and os.path.exists(pretrained_path):
        print(f"Loading pretrained model from {pretrained_path}")
        state = torch.load(pretrained_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

    preds_all = evaluate_model(
        model,
        data_loader,
        device,
        th=th,
        max_len_sec=max_len_sec,
        min_len_sec=min_len_sec,
    )

    if postprocess:
        preds_all = postprocess_preds(
            preds_all,
            dataset,
            event_type=args.event_type,
            page_duration=args.page_duration,
        )

    return preds_all, dataset

def adjust_low_confidence_epochs(
    sleep_preds,
    all_probs,
    micro_event_preds_by_channels,
    *,
    low_conf_threshold=0.4,
):
    """Re-score low-confidence epochs preferring N1/N2 if micro events exist."""
    if len(all_probs) != len(sleep_preds) or not micro_event_preds_by_channels:
        return sleep_preds

    probs_array = np.asarray(all_probs, dtype=np.float32)
    integrated_events = integrate_micro_events(micro_event_preds_by_channels)
    if integrated_events.size == 0:
        return sleep_preds

    adjusted_preds = list(sleep_preds)
    total_samples = integrated_events.shape[0]

    for epoch_idx, prob_vec in enumerate(probs_array):
        if prob_vec.ndim == 0 or prob_vec.size == 0:
            continue

        max_prob = float(prob_vec.max())
        if max_prob > low_conf_threshold:
            continue

        epoch_start = epoch_idx * SAMPLES_PER_EPOCH_25HZ
        if epoch_start >= total_samples:
            break
        epoch_end = min(epoch_start + SAMPLES_PER_EPOCH_25HZ, total_samples)
        if epoch_start >= epoch_end:
            continue

        if not np.any(integrated_events[epoch_start:epoch_end]):
            continue

        sorted_indices = np.argsort(prob_vec)[::-1]
        if not sorted_indices.size:
            continue

        top_index = int(sorted_indices[0])
        for candidate_idx in sorted_indices[1:]:
            candidate_idx = int(candidate_idx)
            if candidate_idx in (2, 3) and candidate_idx != top_index:
                adjusted_preds[epoch_idx] = candidate_idx
                break

    return adjusted_preds


def ensure_micro_event_length(micro_event_preds_by_channels, required_length):
    """Clip or pad micro event arrays to the required length."""
    adjusted = {}
    for channel, events in micro_event_preds_by_channels.items():
        events = np.asarray(events, dtype=int)
        if len(events) < required_length:
            events = np.pad(events, (0, required_length - len(events)), constant_values=0)
        else:
            events = events[:required_length]
        adjusted[channel] = events
    return adjusted


def report_confusion_matrix(title, preds, labels):
    if len(preds) == 0 or len(labels) == 0:
        print(f"{title}: insufficient data")
        return

    labels = np.asarray(labels)
    preds = np.asarray(preds)
    total = len(labels)
    accuracy = float((preds == labels).sum()) / total if total else 0.0

    print(title)
    print(f"Accuracy: {accuracy:.3f} ({(preds == labels).sum()}/{total})")
    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--edf', type=str, default="")
    parser.add_argument('--dest', type=str, default="")
    parser.add_argument('--start_time', type=str, default=None, help='Start time in format "YYYY-MM-DD HH:MM:SS"')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--ver', type=int, default=2)
    parser.add_argument('--num_channels', type=int, default=9)
    parser.add_argument('--fs', type=int, default=50)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--type', type=str, default='spec', choices=['time', 'spec', 'union', 'intersection'])
    parser.add_argument('--seed', type=int, default=0)

    parser.add_argument('--page_duration', type=int, default=10)
    parser.add_argument('--event_type', type=str, default='kcomplex', choices=['kcomplex', 'spindle'])
    parser.add_argument('--pretrained', type=str2bool, default=True)
    parser.add_argument('--th_mul', type=float, default=1.3, help='Threshold multiplier for micro event detection')
    parser.add_argument('--th_n1n2', type=float, default=0.7, help='Probability threshold for N1/N2 filtering')
    parser.add_argument('--low_conf_threshold', type=float, default=0.5, help='Low-confidence threshold for stage adjustment')

    args = parser.parse_args()

    if not (args.edf or args.dest):
        print('Arguments "--edf" or "--dest" required!!!')
        os._exit(1)

    sleep_label_xml_path = args.edf.replace('.edf', '_SLEEP.xml').replace('EDF2', 'EBX/SLEEP')
    if os.path.exists(sleep_label_xml_path):
        sleep_labels, start_time = load_sleep_stage(sleep_label_xml_path)
        args.start_time = start_time
    else:
        print(f"Warning: Ground truth file not found: {sleep_label_xml_path}")
        sleep_labels = None

    print("Predicting arousal events...")
    arousal_preds = pred_arousal(args)

    print("Predicting sleep stages...")
    sleep_preds, sleep_probs = pred_sleep_stage(args)
    sleep_preds = run_postprocess(sleep_preds, 6)

    print(f"Predicting micro events ({args.event_type})...")
    micro_event_preds_by_channels, sleep_dataset = pred_micro_event(args, th_mul=args.th_mul)

    print(f"Filtering micro events with N1/N2 probability threshold {args.th_n1n2}...")
    filtered_micro_events = filter_micro_events_by_sleep_stage(
        micro_event_preds_by_channels,
        sleep_probs,
        th_prob=args.th_n1n2,
    )

    total_before = sum(int(np.sum(events)) for events in micro_event_preds_by_channels.values())
    total_after = sum(int(np.sum(events)) for events in filtered_micro_events.values())
    if total_before == 0:
        kept_ratio = 0.0
    else:
        kept_ratio = (total_after / total_before) * 100
    print(f"Micro events before filtering: {total_before}")
    print(f"Micro events after filtering: {total_after} ({kept_ratio:.1f}% kept)")

    base_time = sleep_dataset.get_start_time()
    filename = os.path.basename(args.edf).replace('.edf', f'_{args.event_type.upper()}_N1N2_FILTERED.xml')
    xml_save_path = os.path.join(args.dest, filename)
    description = "MW_EEG-KCOMP-N1N2" if args.event_type == 'kcomplex' else "MW_EEG-SPIND-N1N2"
    save_micro_events_by_channels(
        base_time,
        filtered_micro_events,
        sfreq=MICRO_EVENT_FS,
        xml_save_path=xml_save_path,
        description=description,
        min_duration=0,
    )
    print(f"Filtered micro events saved to: {xml_save_path}")

    if sleep_labels is None or len(sleep_labels) == 0:
        print("Ground truth sleep labels unavailable; skipping correction metrics.")
        return

    target_len = min(len(sleep_preds), len(sleep_probs), len(sleep_labels))
    if target_len == 0:
        print("No overlapping data between predictions and labels; aborting metrics.")
        return

    sleep_preds = sleep_preds[:target_len]
    sleep_probs = sleep_probs[:target_len]
    sleep_labels = sleep_labels[:target_len]

    required_length = target_len * SAMPLES_PER_EPOCH_25HZ
    filtered_micro_events = ensure_micro_event_length(filtered_micro_events, required_length)

    report_confusion_matrix("Confusion matrix before correction:", sleep_preds, sleep_labels)

    prob_adjusted_preds = adjust_low_confidence_epochs(
        sleep_preds,
        sleep_probs,
        filtered_micro_events,
        low_conf_threshold=args.low_conf_threshold,
    )

    corrected_sleep_stages = correct_sleep_stages(
        arousal_preds,
        prob_adjusted_preds,
        filtered_micro_events,
    )
    corrected_sleep_stages = corrected_sleep_stages[:target_len]

    report_confusion_matrix("Confusion matrix after combined correction:", corrected_sleep_stages, sleep_labels)


if __name__ == '__main__':
    main()
