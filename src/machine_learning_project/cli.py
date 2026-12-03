"""Command-line entry point: `uv run mlp <command>`."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mlp")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("download", help="download the dataset from Zenodo")
    p.add_argument("--signals", action="store_true", help="also fetch the 15.3 GB signal zip")

    sub.add_parser("float-count", help="count floats in the raw signal zip")

    p = sub.add_parser("baselines", help="run LOSO baselines")
    p.add_argument("--task", default="T1", choices=["T1", "T2", "T3"])
    p.add_argument("--modality", nargs="+", default=["physio", "eeg", "fused"])

    p = sub.add_parser("improve", help="run a WP4 improvement stage")
    p.add_argument("stage", choices=["calibration", "models", "regression", "ablation", "objective", "anomaly", "importance"])
    p.add_argument("--calibration", default="rest_ref", choices=["global", "subject_z", "rest_ref"])
    p.add_argument("--level", default="task", choices=["window", "task"])
    p.add_argument("--best", nargs="*", default=[], metavar="TARGET=MODEL",
                   help='ablation only, e.g. "T2 load=RandomForest (tuned)"')

    args = parser.parse_args(argv)

    if args.cmd == "download":
        from .config import SMALL_FILES
        from .download import download, extract_features

        for name in SMALL_FILES:
            download(name)
        extract_features()
        if args.signals:
            download("physiological_data.zip")
    elif args.cmd == "float-count":
        from .raw_signals import float_count

        float_count()
    elif args.cmd == "baselines":
        from .run_baselines import run

        run(task=args.task, modalities=args.modality)
    elif args.cmd == "improve":
        from .run_improvements import run as improve

        best = dict(b.split("=", 1) for b in args.best)
        improve(args.stage, calibration=args.calibration, level=args.level, best=best)


if __name__ == "__main__":
    main()
