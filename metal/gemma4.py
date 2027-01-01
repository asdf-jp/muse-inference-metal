"""Gemma 4 31B text inference for the 80-core M5 Ultra."""

import argparse
import json
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError

from optimizations.gemma4 import assistant_affine, build, files, prepare
from optimizations.gemma4.chat import Config, Inference, Options, TooLong
from optimizations.gemma4.runtime import PROFILES, Runtime
from optimizations.gemma4.weights import LIMIT


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, description in (
        ("build", "Build the native module shared by both profiles"),
        ("model", "Verify pinned inputs. Download only with --download"),
        ("prepare", "Prepare both local drafts and optionally calibrate Turbo"),
        ("check", "Verify the build, target and selected draft"),
        ("chat", "Run an interactive session or answer one --prompt"),
        ("serve", "Start muse-inference on 127.0.0.1"),
    ):
        p = sub.add_parser(
            action,
            help=description,
            description=description,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        if action == "build":
            p.add_argument(
                "--verification", action="store_true", help="Also build the development baseline"
            )
            continue
        if action in ("model", "prepare"):
            p.add_argument(
                "--assistant",
                type=prepare.path,
                default=prepare.MODELS / "assistant",
                help="Original BF16 Assistant directory",
            )
        if action != "prepare":
            p.add_argument(
                "--model",
                type=prepare.path,
                default=prepare.MODELS / "standard",
                help="Target checkpoint directory",
            )
        if action == "model":
            p.add_argument(
                "--download",
                action="store_true",
                help="Fetch missing standard IT and Assistant directories",
            )
            continue
        p.add_argument(
            "--drafts",
            type=prepare.path,
            default=prepare.DRAFTS,
            help="Root for verified local draft exports",
        )
        p.add_argument("--profile", choices=PROFILES, default="standard", help="Inference profile")
        if action == "prepare":
            p.add_argument(
                "--calibration-model",
                type=prepare.path,
                help="Teacher checkpoint for the selected Turbo calibration",
            )
            continue
        p.add_argument(
            "--draft",
            choices=("japanese", "full"),
            default="japanese",
            help="Draft vocabulary. Full W4 requires Standard",
        )
        if action in ("chat", "serve"):
            p.add_argument(
                "--context", type=int, default=LIMIT, help="Prompt plus completion limit"
            )
            p.add_argument("--max-tokens", type=int, default=2048, help="Default completion budget")
            p.add_argument(
                "--temperature", type=float, default=0.8, help="Temperature, zero for greedy"
            )
            p.add_argument("--top-p", type=float, default=0.95, help="Nucleus mass")
            p.add_argument("--top-k", type=int, default=0, help="Candidate cap, zero to disable")
            p.add_argument("--seed", type=int, help="Default seed, random per request if omitted")
            p.add_argument(
                "--cache-gib", type=int, default=24, help="Retained target KV budget in GiB"
            )
        if action == "chat":
            p.add_argument("--system", help="Optional system prompt")
            p.add_argument("--prompt", help="One noninteractive user message")
        if action == "serve":
            p.add_argument("--port", type=int, default=18762, help="Loopback HTTP port")
            p.add_argument(
                "--queue", type=int, default=4, help="Waiting requests behind one inference"
            )
            p.add_argument(
                "--keep", type=int, default=2, help="Resident named sessions, zero to disable reuse"
            )
    return parser.parse_args(argv)


def report(result, *, file=sys.stdout):
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=file, flush=True)


def chat(config, system, prompt):
    worker = Inference(config)
    report(
        dict(
            settings=worker.rt.settings(), defaults=asdict(config.defaults), context=config.context
        ),
        file=sys.stderr,
    )
    initial = [] if system is None else [dict(role="system", content=system)]
    messages = initial
    while True:
        if prompt is None:
            try:
                question = input("you> ")
            except EOFError:
                return
            if question == "/quit":
                return
            if question == "/reset":
                worker.clear("cli")
                messages = initial
                continue
            if not question.strip():
                continue
        else:
            question = prompt
        request = [*messages, dict(role="user", content=question)]
        try:
            result = worker.reply(
                request,
                config.defaults,
                "cli",
                publish=lambda text: print(text, end="", flush=True),
            )
        except TooLong as exc:
            if prompt is not None:
                raise
            print(f"{exc}. Use /reset for a new conversation.", file=sys.stderr)
            continue
        print(flush=True)
        report(
            dict(
                seed=result.seed,
                prompt=result.prompt,
                generated=result.generated,
                cached=result.reused,
                finish_reason=result.reason,
            ),
            file=sys.stderr,
        )
        if prompt is not None:
            return
        messages = [*request, dict(role="assistant", content=result.content)]


def main(args):
    build.environment()
    if args.action == "build":
        build.build("turbo")
        if args.verification:
            build.build("baseline")
        return
    if args.action == "model":
        report(prepare.verify_or_fetch(args.model, args.assistant, args.download))
        return
    if args.action == "prepare":
        if args.profile == "turbo":
            build.check("turbo")
        outputs = prepare.prepare(args.assistant, args.drafts, args.profile, args.calibration_model)
        for kind, result in outputs.items():
            report(dict(kind=kind, **result))
        return
    draft = prepare.locate(args.drafts, args.profile, args.draft)
    if not (build.location("turbo") / "current.json").is_file():
        raise ValueError("Missing native build. Run python gemma4.py build first.")
    layout = files.identify(args.model)
    if not (draft / "config.json").is_file():
        how = "python gemma4.py prepare"
        if args.profile == "turbo":
            how += " --profile turbo --calibration-model /path/to/teacher"
        raise ValueError(f"Missing {draft.name} draft. Run {how} or check --drafts.")
    if args.action == "check":
        _, info = build.check("turbo")
        files.verify(args.model)
        recipe = assistant_affine.inspect(draft, args.profile, target=layout)
        report(Runtime.describe(args.profile, layout, recipe, info))
        return
    config = Config(
        args.model,
        draft,
        args.profile,
        Options(args.max_tokens, args.seed, args.temperature, args.top_p, args.top_k),
        args.context,
        getattr(args, "keep", 1),
        args.cache_gib,
        getattr(args, "queue", 0),
    )
    if args.action == "chat":
        chat(config, args.system, args.prompt)
    else:
        from optimizations.gemma4.serving import MODEL_ID, serve

        serve(config, args.port, MODEL_ID + ("-oq4e" if layout == "mixed" else ""))


if __name__ == "__main__":
    try:
        main(parse())
    except KeyboardInterrupt:
        sys.exit(130)
    except PackageNotFoundError as exc:
        sys.exit(
            f"gemma4: {exc}. Activate the Gemma venv and install "
            "optimizations/gemma4/requirements.lock with --require-hashes."
        )
    except (OSError, ValueError, RuntimeError, ArithmeticError) as exc:
        sys.exit(f"gemma4: {exc}")
