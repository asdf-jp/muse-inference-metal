#!/usr/bin/env python3
"""One build and runtime entry point for Exact and Turbo."""
import argparse
import os
from pathlib import Path
import sys

from scripts.build import build, current
from scripts.core import DEFAULT_WORK, VARIANTS, archives, check_python, model, stock
from scripts.runtime import command, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("fetch", "model", "build", "check", "serve"):
        p = actions.add_parser(name)
        p.add_argument("--work", type=Path, default=DEFAULT_WORK)
        if name in ("fetch", "build"):
            p.add_argument("--archives", type=Path, help="Checked common source cache")
        if name == "fetch":
            p.add_argument("--include-reference", action="store_true",
                           help="Also fetch the original upstream archive for audit_notices.py")
        if name in ("build", "check", "serve"):
            p.add_argument("--variant", choices=VARIANTS, required=True)
        if name in ("serve", "model", "check"):
            p.add_argument("--models", type=Path, help="Parent of metal-int4-text-vision")
        if name == "model":
            p.add_argument("--download", action="store_true", help="Fetch missing files from Meta's HF repo")
        if name == "build":
            p.add_argument("--jobs", type=int, default=8)
        if name == "serve":
            p.add_argument("--port", type=int, default=18761)
            p.add_argument("--context", type=int, default=1048576)
            p.add_argument("--concurrency", type=int, default=1)
            p.add_argument("--keep", type=int, default=1)
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    cache = (getattr(args, "archives", None) or work / "archives").expanduser().resolve()
    models = (getattr(args, "models", None) or work / "models").expanduser().resolve()
    if args.action == "fetch":
        archives(cache, download=True, include_reference=args.include_reference)
    elif args.action == "model":
        model(models, download=args.download)
    elif args.action == "build":
        build(work, args.variant, cache, args.jobs)
    else:
        check_python()
        stock()
        package, meta = current(work, args.variant)
        print(args.variant, meta["generation"], "worker", meta["worker"],
              "metallib", meta["metallib"], flush=True)
        if args.action == "serve" or args.models:
            pte = model(models)
        if args.action == "serve":
            cmd = command(package, pte, args.port, args.context, args.concurrency, args.keep)
            env = environment(args.variant, package.parents[1] / "runtime-cache")
            os.execve(cmd[0], cmd, env)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError, BlockingIOError) as exc:
        sys.exit(f"glimmer: {exc}")

