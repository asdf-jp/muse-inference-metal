"""Build local draft directories with independent, atomic publication."""

import shutil
from pathlib import Path

from . import assistant_affine as affine
from . import files
from .build import WORK

MODELS = WORK / "models"
DRAFTS = WORK / "drafts"


def path(value):
    return Path(value).expanduser().absolute()


def locate(directory, profile, kind):
    if profile == "turbo" and kind != "japanese":
        raise ValueError("The full W4 draft requires --profile standard")
    return directory / ("turbo" if profile == "turbo" else kind)


def verify_or_fetch(model, assistant, download):
    if model.resolve().is_relative_to(assistant.resolve()) or assistant.resolve().is_relative_to(
        model.resolve()
    ):
        raise ValueError("Keep the target and Assistant in separate directories")
    installed = {}
    for default, folder in (("standard", model), ("assistant", assistant)):
        if download and not folder.exists():
            files.download(default, folder)
        name = files.verify(folder, None if default == "standard" else "assistant")
        installed[name] = dict(verified=True, revision=files.MODELS[name]["rev"])
    return installed


def prepare(assistant, directory, profile, teacher):
    """Reuse only pinned exports and never train on incoming user messages."""
    from .calibration import calibrate

    if profile == "turbo" and teacher is None:
        raise ValueError("--profile turbo requires an explicit --calibration-model")
    if profile == "standard" and teacher is not None:
        raise ValueError("Calibration is only for --profile turbo")
    files.verify(assistant, "assistant")
    sources = [assistant]
    if teacher is not None:
        sources.append(teacher)
        target = files.verify(teacher)
    for source in sources:
        if directory.resolve().is_relative_to(source.resolve()):
            raise ValueError("Choose an output directory outside the models")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    outputs = {}
    for kind, digest in (("japanese", affine.JAPANESE), ("full", affine.FULL)):
        dest = directory / kind
        if not dest.exists():
            if shutil.disk_usage(directory).free < 1 << 30:
                raise OSError("Reserve at least 1 GiB for draft preparation")
            with files.unpublished(dest, *sources) as pending:
                result = affine.convert(assistant, pending, kind)
            outputs[kind] = result
        else:
            recipe = affine.inspect(dest, "standard")
            if recipe["sha256"] != digest:
                raise ValueError(f"Unexpected {kind} draft in output directory")
            outputs[kind] = dict(event="verified", recipe=recipe)
    if teacher is not None:
        dest = directory / "turbo"
        if not dest.exists():
            if shutil.disk_usage(directory).free < 1 << 30:
                raise OSError("Reserve at least 1 GiB for calibration")
            with files.unpublished(dest, *sources) as pending:
                outputs["turbo"] = calibrate(teacher, directory / "japanese", pending)
                affine.require_teacher(outputs["turbo"]["recipe"], target)
        else:
            recipe = affine.inspect(dest, "turbo")
            affine.require_teacher(recipe, target)
            outputs["turbo"] = dict(event="verified", recipe=recipe)
        outputs["turbo"]["teacher"] = target
    return outputs
