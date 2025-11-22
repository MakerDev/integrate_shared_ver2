#!/usr/bin/env python3
"""CLI wrapper for running the integrated sleep scoring pipeline."""

import argparse
import textwrap
from pathlib import Path

from IntegrateFinal import IntegrateFinal


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run end-to-end sleep scoring + micro-event + chin/EOG inference and export XML files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """
            Examples:
              python integrate_score.py --edf sample.edf --dest ./output
              python integrate_score.py --edf sample.edf --dest ./output --start_time "2024-12-01 23:10:00"
            """
        ),
    )
    parser.add_argument('--edf', type=str, default="/home/honeynaps/data/GOLDEN/EDF2/SCH_M_30_OB_230617R3_SE.edf")
    parser.add_argument('--dest', type=str, default="/home/honeynaps/data/shared/integrate_shared/preds")
    parser.add_argument('--start_time', type=str, default=None)
    parser.add_argument('--gpu', type=int, default=0, help='GPU index (default: 0; CPU if unavailable).')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for deterministic behaviour.')
    parser.add_argument('--num_channels', type=int, default=9, help='Expected PSG channel count for arousal model.')
    parser.add_argument('--fs', type=int, default=50, help='Sampling rate used by sleep-stage model (default: 50).')
    parser.add_argument('--tag', type=str, default='', help='Optional run tag forwarded to sub-models.')
    parser.add_argument('--page_duration', type=int, default=10, help='Micro-event window length in seconds (default: 10).')
    parser.add_argument('--micro_event_types', nargs='+', default=['kcomplex', 'spindle'], help='Micro events to predict (default: kcomplex spindle).')
    parser.add_argument('--th_mul', type=float, default=1.0, help='Threshold multiplier passed to micro-event detector.')
    parser.add_argument('--micro_stage_th', type=float, default=0.85, help='Probability threshold for stage-based micro filtering fallback.')
    parser.add_argument('--high_conf_stage_threshold', type=float, default=0.8, help='Confidence threshold for REM/W/N3 micro filtering.')
    parser.add_argument('--no_filter_micro_by_stage', action='store_true', help='Disable filtering micro events using stage confidence.')
    parser.add_argument('--no_filter_micro_overlap_arousal', action='store_true', help='Keep micro events overlapping arousal predictions.')
    parser.add_argument('--no_cascade_rules', action='store_true', help='Disable cascading association-rule updates.')
    parser.add_argument('--no_eog', dest='export_eog', action='store_false', help='Skip exporting EOG XML (default: export).')
    parser.add_argument('--no_low_chin', dest='export_low_chin', action='store_false', help='Skip exporting low chin tone XML (default: export).')
    parser.add_argument('--final_postprocess', action='store_true', help='Apply run_postprocess after association rules.')
    parser.add_argument('--no_pretrained', action='store_true', help='Skip loading pretrained micro-event models.')
    parser.add_argument('--print_summary', action='store_true', help='Print a summary of results after processing.')
    return parser.parse_args()


def main():
    args = parse_args()
    edf_path = Path(args.edf).expanduser().resolve()
    output_dir = Path(args.dest).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = IntegrateFinal(
        edf_path,
        output_dir,
        start_time=args.start_time,
        gpu=args.gpu,
        seed=args.seed,
        num_channels=args.num_channels,
        fs=args.fs,
        tag=args.tag,
        page_duration=args.page_duration,
        micro_event_types=args.micro_event_types,
        cascade_rule_updates=not args.no_cascade_rules,
        filter_micro_events_by_stage=not args.no_filter_micro_by_stage,
        filter_micro_overlap_arousal=not args.no_filter_micro_overlap_arousal,
        export_eog_events=args.export_eog,
        export_low_chin_events=args.export_low_chin,
        final_postprocess=args.final_postprocess,
        high_conf_stage_threshold=args.high_conf_stage_threshold,
        micro_stage_threshold=args.micro_stage_th,
        th_mul=args.th_mul,
        no_pretrained=args.no_pretrained,
    )

    summary, artifacts = detector()
    export_paths = artifacts.get('export_paths', {})
    log_path = artifacts.get('log_path')

    print('\n=== Exported XML files ===')
    for label, path in (
        ('Sleep stages', export_paths.get('sleep_stage')),
        ('Micro events', export_paths.get('micro_event')),
        ('EOG events', export_paths.get('eog')),
        ('Low chin tone', export_paths.get('low_chin')),
    ):
        if path:
            print(f"- {label}: {path}")
        else:
            print(f"- {label}: (skipped)")

    if log_path:
        print(f"Log file: {log_path}")

    if summary and args.print_summary:
        print('\n=== Summary ===')
        for key in ('accuracy_before', 'accuracy_after', 'accuracy_postprocess'):
            value = summary.get(key)
            text = 'NA' if value is None or not isinstance(value, (int, float)) else f"{value:.3f}"
            print(f"{key}: {text}")
        print(f"Valid samples: {summary.get('valid_samples', 0)}")


if __name__ == '__main__':
    main()
