"""Offline reconstruction of the calibrated draft from synthetic inputs only."""

import gc
from time import perf_counter


def calibrate(model, source, destination):
    if not __debug__:
        raise RuntimeError("Enable checks before calibrating")

    from .. import assistant_affine, files
    from .corpus import collect, dialogues, progress
    from .export import repack
    from .fit import fit

    start = perf_counter()
    target = files.identify(model)
    histories = dialogues(model, source)
    gc.collect()
    draft, examples = collect(model, source, histories)
    gains, layers = fit(draft, examples)
    result = repack(source, destination, layers, gains)
    progress(
        "calibrated",
        teacher=target,
        sha256=result["recipe"]["sha256"],
        gains=gains,
        seconds=perf_counter() - start,
    )
    assistant_affine.inspect(destination, "turbo")
    return result
