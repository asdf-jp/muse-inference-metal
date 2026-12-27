"""Export only public measurements. Rebuild the report without a model, runtime or GPU."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def destination(path):
    """Commit a complete report in a new directory. Never mix campaigns."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".report-") as temp:
        staging = Path(temp) / "output"
        staging.mkdir()
        yield staging
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output appeared during rendering: {path}")
        staging.rename(path)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("collect", help="Validate completed runs and write three source CSVs")
    export.add_argument("--runs", type=Path, required=True)
    export.add_argument("--data", type=Path, required=True)
    report = commands.add_parser("render", help="Recompute statistics, tables and SVG charts")
    report.add_argument("--data", type=Path, default=Path("docs/data/measured"))
    report.add_argument("--out", type=Path, default=Path(".local/results"),
                        help="A new directory (default: .local/results)")
    report.add_argument("--full", action="store_true", help="Require every planned trial")
    args = parser.parse_args()
    if args.action == "collect":
        from results.data import extract
        if args.data.resolve().is_relative_to(args.runs.resolve()):
            parser.error("Keep the public export separate from raw runs")
        with destination(args.data) as target:
            extract(args.runs.resolve(), target)
    else:
        from results.tables import summarize
        from results.paired import compare, full_check
        with destination(args.out) as target:
            runs, waves, requests, grouped, costs = summarize(args.data, target)
            if args.full:
                full_check(runs, waves, requests)
            pairs = compare(waves, requests, target)
            from results.report import render
            render(target, runs, waves, requests, grouped, costs, pairs)
        print(f"Rebuilt {len(waves)} windows from {len(requests)} requests in {args.out}")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from None
