"""CLI for ml-scaler-pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import Log1pScaler, MinMaxScaler, RobustScaler, StandardScaler

SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    "log1p": Log1pScaler,
}


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-scaler-pipeline", description="Fit a scaler on a JSON matrix and transform it."
    )
    p.add_argument(
        "matrix",
        nargs="?",
        default="-",
        type=Path,
        help="JSON matrix file (list of rows) or - (stdin)",
    )
    p.add_argument("--scaler", choices=list(SCALERS), default="standard")
    p.add_argument(
        "--inverse",
        action="store_true",
        help="apply inverse transform after fitting (round-trip check)",
    )
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        text = (
            sys.stdin.read() if str(args.matrix) == "-" else args.matrix.read_text(encoding="utf-8")
        )
        matrix = json.loads(text)
        scaler = SCALERS[args.scaler]().fit(matrix)
        transformed = scaler.transform(matrix)
        output = scaler.inverse_transform(transformed) if args.inverse else transformed
        result = {"scaler": args.scaler, "params": scaler.to_dict()["params"], "output": output}
        print(json.dumps(result, indent=2) if args.json else output)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
