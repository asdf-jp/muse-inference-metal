"""Teacher-forced hidden states for an offline, causal three-step loss.

The target covers all IDs and attention positions. Only completed synthetic
conversations participate in calibration. Live inference never sees labels.
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np


@dataclass
class Sequence:
    label: str
    origin: int
    embeddings: mx.array
    previous: mx.array
    planes: list
    teacher: mx.array

    def __len__(self):
        return len(self.previous)

    def arrays(self):
        return [*self.planes, self.teacher, self.previous, self.embeddings]


def data(rt, opened, ids, label):
    """Only for synthetic, previously completed dialogues."""
    if not __debug__ or not (
        2 <= len(ids) <= 2048 and ids[-1] in rt.stop and all(x not in rt.stop for x in ids[:-1])
    ):
        raise ValueError("Use a complete natural label sequence")
    words = ids[:-1]
    n = len(words)
    if not 1 <= n <= 1024:
        raise ValueError("Use a label sequence no longer than a single sliding window")
    start = len(opened.prompt)
    if not 1024 <= start <= 262144 - n:
        raise ValueError("Use a legal long development prompt")
    opened.check()
    state = opened.fork()
    prior = state.draft.hidden
    old = rt.engine.assistant_kv(state.kv)
    assert (
        len(old) == 4 and old[0].shape == (1, 16, 1024, 256) and old[2].shape == (1, 4, start, 512)
    )
    active = []
    rows = []
    mx.eval(old, prior)
    q = rt.draft.token_ids
    assert q.shape == (32768,) and prior.shape == (1, 5376)
    asked = q.tolist()
    assert len(set(asked)) == 32768 and min(asked) >= 0 and max(asked) < 262144
    for j in range(0, n, 16):
        tokens = words[j : j + 16]
        m = len(tokens)
        parents = list(range(-1, m - 1))
        assert state.kv.offset == start + j
        with rt._verification_scope(parents, True, m):
            scores, hidden = rt.engine.tree(state.kv, tokens, parents, rt.taps)
            assert scores.shape == (m, 262144) and hidden.shape == (m, 5376)
            mx.eval(scores, hidden)
        state.kv.select(list(range(m)))
        assert state.kv.offset == start + j + m
        if not mx.all(mx.isfinite(scores)).item() or not mx.all(mx.isfinite(hidden)).item():
            raise ValueError("Non-finite supervision")
        # Use ordinary target probabilities computed on all 262,144 IDs.
        # Restrict the *supervision* only after the nucleus boundary.
        dense = rt.ext.shortlist_probabilities(scores, 0.8, 0.95, 0, asked)
        p = mx.array(np.asarray(dense, dtype=np.float32))
        mx.eval(p)
        rows.append(p)
        active.append(hidden)
        del scores, dense, hidden
    current = rt.engine.assistant_kv(state.kv)
    embed = rt.engine.embed(mx.array(words, dtype=mx.int32))
    before = mx.concatenate([prior, *active], axis=0)[:-1]
    planes = [mx.concatenate([old[i], x[:, :, -n:, :]], axis=2) for i, x in enumerate(current)]
    values = mx.concatenate(rows, axis=0)
    seq = Sequence(label, start, embed, before, planes, values)
    mx.eval(seq.arrays())
    assert seq.embeddings.shape == seq.previous.shape == (n, 5376) and seq.teacher.shape == (
        n,
        32768,
    )
    assert mx.min(values).item() >= 0.0 and mx.max(mx.sum(values, axis=-1)).item() <= 1.000002
    for a, b in zip(planes, current, strict=True):
        assert a.shape[2] >= b.shape[2]
        assert mx.array_equal(a[:, :, -b.shape[2] :].view(mx.uint16), b.view(mx.uint16)).item()
    assert mx.array_equal(before[:1], prior).item()
    assert all(mx.all(mx.isfinite(z)).item() for z in seq.arrays())
    opened.check()
    return seq


def mask(left, total, start, count, window):
    # 'left' keys precede the first label. For recursive steps use the
    # starting position, not the position of the teacher-forced next word.
    pos = mx.arange(left + start, left + start + count)[:, None]
    j = mx.arange(total)[None, :]
    valid = j < pos
    return (valid & (j >= pos - window)) if window else valid


class Tutor:
    # Only the gain vectors are trainable. Each accepted change goes
    # into existing RMS weights; no test-time matrix or additional head.
    names = ("inp", "post", "pre_ff", "post_ff", "q_norm")

    def __init__(self, draft):
        assert (
            draft.recipe["group"] == 64 and draft.recipe["head"] == 8 and draft.recipe["body"] == 4
        )

        def expand(w, bits=4):
            return mx.dequantize(*w, group_size=64, bits=bits)

        self.pre = expand(draft.pre)
        self.post = expand(draft.post)
        self.head = expand(draft.head, 8)
        self.norm = draft.norm
        self.layers = [
            {k: (expand(v) if isinstance(v, tuple) else v) for k, v in a.items()}
            for a in draft.layers
        ]
        self.raw = [a[k] for a in draft.layers for k in self.names]
        self.freq = mx.concatenate(
            [
                mx.power(1.0e6, mx.arange(0, 128, 2).astype(mx.float32) / 512.0),
                mx.full((192,), float("inf")),
            ]
        )
        mx.eval(self.pre, self.post, self.head, self.norm, self.layers, self.freq)
        self.count = sum(t.size for t in self.raw)

    def zeros(self):
        return [mx.zeros(t.shape, dtype=mx.float32) for t in self.raw]

    def weights(self, delta):
        return [
            (a.astype(mx.float32) * mx.exp(z)).astype(a.dtype)
            for a, z in zip(self.raw, delta, strict=True)
        ]

    @staticmethod
    def prepare(seq, start, count):
        if not (0 <= start < len(seq) and start + count <= len(seq)):
            raise IndexError("Forecast positions beyond the sequence")
        return (
            mask(1024, 1024 + len(seq), start, count, 1024),
            mask(seq.origin, seq.origin + len(seq), start, count, 0),
        )

    def step(self, weights, x, h, seq, left, masks):
        z = mx.concatenate([x, h], axis=1) @ self.pre.T
        return self.hidden(weights, z, seq, left, masks)

    def projection(self, weights, index, name, x):
        return x @ self.layers[index][name].T

    def hidden(self, weights, z, seq, left, masks):
        def norm(z, w):
            return mx.fast.rms_norm(z, w, 1.0e-6)

        m = len(z)
        for i, a in enumerate(self.layers):
            full = i == 3
            size = 512 if full else 256
            inp, post, ff, done, nq = weights[5 * i : 5 * i + 5]
            q = self.projection(weights, i, "q", norm(z, inp))
            q = norm(q.reshape(m, 32, size), nq).transpose(1, 0, 2)[None]
            q = mx.fast.rope(
                q,
                size,
                traditional=False,
                base=None if full else 1.0e4,
                scale=1.0,
                offset=seq.origin + left,
                freqs=self.freq if full else None,
            )
            k, v = seq.planes[(2 if full else 0) : (4 if full else 2)]
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=masks[int(full)])
            projected = self.projection(weights, i, "o", y.transpose(0, 2, 1, 3).reshape(m, -1))
            z = z + norm(projected, post)
            g, u = mx.split(self.projection(weights, i, "gate_up", norm(z, ff)), 2, axis=1)
            gelu = (0.5 * g * (1 + mx.tanh(0.7978845608 * (g + 0.044715 * g**3)))) * u
            z = (z + norm(self.projection(weights, i, "down", gelu), done)) * a["scalar"]
        return norm(z, self.norm)

    def chain(self, delta, seq, left=0, count=None, depth=3, weights=None):
        if count is None:
            count = len(seq) - left - depth + 1
        assert count > 0 and left + count + depth - 1 <= len(seq)
        if weights is None:
            weights = self.weights(delta)
        h = seq.previous[left : left + count]
        masks = self.prepare(seq, left, count)
        outputs = []
        for j in range(depth):
            pos = left + j
            hidden = self.step(weights, seq.embeddings[pos : pos + count], h, seq, left, masks)
            logits = hidden @ self.head.T
            outputs.append(logits.astype(mx.float32))
            if j < depth - 1:
                h = hidden @ self.post.T
        return mx.stack(outputs, axis=0)

    @staticmethod
    def target(seq, start, count, depth):
        return mx.stack([seq.teacher[start + j : start + j + count] for j in range(depth)], axis=0)

    @staticmethod
    def loss(logits, y):
        z = mx.logsumexp(logits, axis=-1)
        return z * mx.sum(y, axis=-1) - mx.sum(logits * y, axis=-1)
