"""Recompute the single selected rank loss and fourth epoch, with fixed order."""

from copy import copy
from hashlib import sha256
from io import BytesIO
from random import Random
from time import perf_counter

import mlx.core as mx
import numpy as np

from .corpus import progress
from .teacher import Tutor

FIELDS = ("q", "gate_up")


def vectors(draft):
    if not (
        draft.reach_budget
        and draft.recipe["body"] == 4
        and draft.recipe["head"] == 8
        and draft.recipe["group"] == 64
        and draft.recipe["rows"] == 32768
        and len(draft.layers) == 4
    ):
        raise ValueError("Use only the four-layer W4/W8 draft")
    return [a[k].shape for a in draft.layers for k in Tutor.names] + [
        (a[k][1].shape[0],) for a in draft.layers for k in FIELDS
    ]


def folded(draft, delta):
    shapes = vectors(draft)
    if len(delta) != len(shapes) or any(x.shape != s for x, s in zip(delta, shapes)):
        raise ValueError("Wrong vector layout")
    out = copy(draft)
    blocks = out.layers = [dict(a) for a in draft.layers]
    check = []
    for i, a in enumerate(blocks):
        for j, k in enumerate(Tutor.names):
            raw = a[k]
            a[k] = (raw.astype(mx.float32) * mx.exp(delta[i * 5 + j])).astype(raw.dtype)
            check.append(mx.all(mx.isfinite(a[k])))
        for j, k in enumerate(FIELDS):
            w, s, b = a[k]
            assert s.shape == b.shape and s.ndim == 2
            g = mx.exp(delta[20 + 2 * i + j])[:, None]
            # Same W4 codes, group boundaries, and affine reconstruction.
            # Both scales and intercepts receive the output multiplier.
            ss = (s.astype(mx.float32) * g).astype(s.dtype)
            bb = (b.astype(mx.float32) * g).astype(b.dtype)
            check.extend([mx.all(mx.isfinite(ss)), mx.all(mx.isfinite(bb))])
            a[k] = w, ss, bb
    if not mx.all(mx.stack(check)).item():
        raise ArithmeticError("Invalid folded channel")
    mx.eval(blocks)
    return out


class Channels(Tutor):
    def __init__(self, draft):
        super().__init__(draft)
        self.shapes = vectors(draft)
        self.count = sum(int(np.prod(shape)) for shape in self.shapes)
        self.draft = draft

    def zeros(self):
        return [mx.zeros(shape, dtype=mx.float32) for shape in self.shapes]

    def weights(self, delta):
        return super().weights(delta[:20]) + [mx.exp(x) for x in delta[20:]]

    def projection(self, weights, index, name, x):
        y = super().projection(weights, index, name, x)
        if name not in FIELDS:
            return y
        return (y.astype(mx.float32) * weights[20 + 2 * index + FIELDS.index(name)]).astype(y.dtype)


def margin(z, t):
    # Sort only 16 candidates. The set is locally constant away from
    # changes of order. Backpropagate through the selected scores.
    u = mx.stop_gradient(z)
    idx = mx.argpartition(-u, 15, axis=-1)[:, :, :16]
    perm = mx.argsort(-mx.take_along_axis(u, idx, axis=-1), axis=-1)
    top = mx.take_along_axis(z, mx.take_along_axis(idx, perm, axis=-1), axis=-1)
    scales = 0.75
    rivals = mx.stack(
        [mx.logsumexp(top[i, :, k - 1 :] / scales, axis=-1) for i, k in enumerate((6, 3, 1))]
    )[:, :, None]
    d = rivals - z / scales
    return scales * mx.sum(t * mx.logaddexp(0.0, d), axis=-1)


def batches(corpus, size=48):
    # Include all valid 3-deep starts. Keep each training unit within one
    # verified dialogue so that no mask plane can see a different session.
    for i, seq in enumerate(corpus):
        rows = len(seq) - 2
        if rows < 1:
            raise ValueError("Need 3 pending words to train this chain")
        n = (rows + size - 1) // size
        for j in range(n):
            first, end = rows * j // n, rows * (j + 1) // n
            yield i, first, end - first


class Adam:
    def __init__(self, model):
        self.delta = model.zeros()
        self.m = model.zeros()
        self.v = model.zeros()
        self.steps = 0

    def advance(self, g, lr):
        self.steps += 1
        b1, b2 = 0.9, 0.999
        self.m = [b1 * a + (1 - b1) * b for a, b in zip(self.m, g, strict=True)]
        self.v = [b2 * a + (1 - b2) * mx.square(b) for a, b in zip(self.v, g, strict=True)]
        q, r = 1 - b1**self.steps, 1 - b2**self.steps
        self.delta = [
            mx.clip(w - lr * (u / q) / (mx.sqrt(v / r) + 1e-7), -0.18, 0.18)
            for w, u, v in zip(self.delta, self.m, self.v, strict=True)
        ]


def digest(delta, count):
    vector = np.concatenate([np.asarray(v).reshape(-1) for v in delta])
    if (
        not np.isfinite(vector).all()
        or vector.dtype != np.float32
        or vector.shape != (count,)
        or np.max(np.abs(vector)) > 0.180001
    ):
        raise ValueError("Unexpected calibration vector")
    buffer = BytesIO()
    np.save(buffer, vector, allow_pickle=False)
    return sha256(buffer.getvalue()).hexdigest()


def fit(draft, train):
    if not __debug__ or len(train) != 72 or len({s.label for s in train}) != len(train):
        raise ValueError("Missing or repeated calibration sequences")
    model = Channels(draft)
    zero = model.zeros()
    mx.eval(zero)
    ref = {}
    for i, left, n in batches(train):
        p = mx.softmax(model.chain(zero, train[i], left, n), axis=-1)
        mx.eval(p)
        ref[i, left, n] = p
    progress(
        "teacher", count=model.count, positions=sum(x[2] for x in ref), peak=mx.get_peak_memory()
    )
    priority = mx.array([1.35, 1.05, 0.60], dtype=mx.float32)[:, None]
    rng = Random(23197)
    opt = Adam(model)
    w = 0.42
    for epoch in range(1, 5):
        tick = perf_counter()
        order = list(ref)
        rng.shuffle(order)
        rate = 0.0016 * (1.0 if epoch <= 3 else 0.5)
        scores = []
        for i, left, n in order:
            seq = train[i]
            target = model.target(seq, left, n, 3)
            mixed = (0.65 - w) * target + 0.35 * ref[i, left, n]

            def loss(tuned):
                pred = model.chain(tuned, seq, left, n)
                value = model.loss(pred, mixed) + w * margin(pred, target)
                return mx.mean(priority * value)

            obj, grad = mx.value_and_grad(loss)(opt.delta)
            opt.advance(grad, rate)
            mx.eval(obj, opt.delta, opt.v, opt.m)
            scores.append((obj.item(), n))
        if not all(np.isfinite(y) for y, _ in scores):
            raise ArithmeticError("Non-finite calibration")
        sha = digest(opt.delta, model.count)
        progress(
            "epoch",
            epoch=epoch,
            steps=opt.steps,
            loss=sum(a * b for a, b in scores) / sum(b for a, b in scores),
            sha256=sha,
            peak=mx.get_peak_memory(),
            seconds=perf_counter() - tick,
        )
    return sha, folded(draft, opt.delta).layers
