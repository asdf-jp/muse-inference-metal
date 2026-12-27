"""Verify committed FP32 rows with isolated observers and the pinned official worker."""
import argparse
from pathlib import Path

from scripts.build import build
from scripts.core import DEFAULT_WORK, check_python, stock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    make = actions.add_parser("build", help="Build the two non-deployable test workers")
    make.add_argument("--work", type=Path, default=DEFAULT_WORK)
    make.add_argument("--archives", type=Path)
    make.add_argument("--jobs", type=int, default=8)
    run = actions.add_parser("run", help="Use ordinary workers and isolated test workers, sequentially")
    run.add_argument("--work", type=Path, default=DEFAULT_WORK)
    run.add_argument("--models", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--suite", choices=("single", "shared", "independent", "boundary", "bridge", "serial", "archive"), default="single")
    run.add_argument("--trial", help="One historical xhigh trial, e.g. vxedge. Requires --suite archive.")
    run.add_argument("--k", type=int, choices=(8, 64, 512), default=8, help="Shared suite input in Ki tokens")
    args = p.parse_args()
    work = args.work.expanduser().resolve()
    check_python()
    stock()
    if args.action == "build":
        archives = (args.archives or work / "archives").expanduser().resolve()
        for kind in ("test-reference", "test-exact"):
            build(work, kind, archives, args.jobs)
        return
    if args.k != 8 and args.suite != "shared":
        p.error("--k is for the shared suite only")
    if (args.suite=="archive") != bool(args.trial):
        p.error("Use --suite archive and --trial together")
    from bench.verify import verify
    verify(work, (args.models or work / "models").expanduser().resolve(),
           args.out.expanduser().resolve(), args.suite, args.k, args.trial)


if __name__ == "__main__":
    main()
