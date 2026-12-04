"""Prepare benchmark data, run inference, or score results through one entry point."""

import argparse
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
BENCHMARKS = {path.parent.name: path.parent for path in ROOT.glob("*/*/inference.json")}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, add_help=False, allow_abbrev=False,
        epilog="Add --benchmark NAME --help to see the selected command's options.",
    )
    parser.add_argument("command", nargs="?", choices=("prepare", "infer", "score"))
    parser.add_argument("--benchmark", choices=sorted(BENCHMARKS))
    parser.add_argument("--out", help="Output directory (defaults to the benchmark's data or outputs directory)")
    parser.add_argument("-h", "--help", action="store_true", help="Show command help")
    args, options = parser.parse_known_args(argv)
    if args.command is None or args.benchmark is None:
        if args.help or not argv:
            parser.print_help()
            return
        parser.error("a command and --benchmark are required")

    directory = BENCHMARKS[args.benchmark]
    understanding = directory.parent.name == "understanding"
    data = Path("evaluation/data") / args.benchmark
    output = Path("outputs") / args.benchmark

    def has_option(name):
        return any(value == name or value.startswith(name + "=") for value in options)

    def default(name, value):
        if not has_option(name):
            options.extend((name, str(value)))

    if args.help:
        options.append("--help")
    if args.command == "infer":
        module = "evaluation.infer"
        options.extend(("--benchmark", args.benchmark))
        default("--data", data)
        options.extend(("--out", args.out or str(output)))
    else:
        suffix = "prepare" if args.command == "prepare" else "evaluate"
        module = ".".join((*directory.relative_to(ROOT.parent).parts, suffix))
        if args.command == "prepare":
            destination = Path(args.out) if args.out else data
            if destination.suffix == ".jsonl":
                parser.error("prepare --out is a directory, not a JSONL filename")
            options.extend(("--out", str(destination if understanding else destination / "records.jsonl")))
        else:
            if not has_option("--results"):
                default("--data", data)
                if understanding:
                    default("--predictions", output / "predictions.jsonl")
                else:
                    default("--images", output / "images")
            options.extend(("--out", args.out or str(output / "scores")))

    previous = sys.argv
    sys.argv = [f"python -m evaluation {args.command} --benchmark {args.benchmark}", *options]
    try:
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = previous


if __name__ == "__main__":
    main()
