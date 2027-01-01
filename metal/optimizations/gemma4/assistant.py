"""A request-local Assistant view over immutable, verified target KV."""

from dataclasses import dataclass

import mlx.core as mx

from . import assistant_affine as affine
from .tree import Search, configure
from .weights import HIDDEN, LIMIT, VOCAB


@dataclass
class AssistantCache:
    kv: object
    offset: int = 0
    hidden: object = None

    def fork(self, target):
        return AssistantCache(target, self.offset, self.hidden)

    def arrays(self):
        return [self.hidden] if self.hidden is not None else []

    @property
    def bytes(self):
        return self.hidden.nbytes if self.hidden is not None else 0


class Assistant:
    token_ids = None

    def new_cache(self, target):
        return AssistantCache(target)

    def __init__(self, path, target, ext, recipe, turbo, *, teacher=False):
        self.recipe = recipe
        self.reach_budget = turbo or teacher
        tensors = mx.load(str(path / "model.safetensors"))
        output_size = self.recipe["rows"]
        if output_size != VOCAB:
            ids = tensors.pop(affine.TABLE)
            if (
                ids.shape != (output_size,)
                or ids.dtype != mx.int32
                or not mx.all(ids[1:] > ids[:-1]).item()
                or ids[0].item() < 0
                or ids[-1].item() >= VOCAB
            ):
                raise ValueError("Expected sorted unique Assistant token IDs")
            self.token_ids = ids

        def read(name, *shape):
            return affine.read(tensors, self.recipe, name, shape)

        self.ext = ext
        self.target = target
        self.pre = read("pre_projection.weight", 1024, 2 * HIDDEN)
        self.post = read("post_projection.weight", HIDDEN, 1024)
        self.norm = read("model.norm.weight", 1024)
        self.head = read(affine.HEAD, output_size, 1024)
        self.layers = []
        for i in range(4):
            d = 512 if i == 3 else 256
            p = f"model.layers.{i}."
            self.layers.append(
                dict(
                    inp=read(p + "input_layernorm.weight", 1024),
                    post=read(p + "post_attention_layernorm.weight", 1024),
                    pre_ff=read(p + "pre_feedforward_layernorm.weight", 1024),
                    post_ff=read(p + "post_feedforward_layernorm.weight", 1024),
                    scalar=read(p + "layer_scalar", 1),
                    q=read(p + "self_attn.q_proj.weight", 32 * d, 1024),
                    q_norm=read(p + "self_attn.q_norm.weight", d),
                    o=read(p + "self_attn.o_proj.weight", 1024, 32 * d),
                    gate_up=affine.combine(
                        [read(p + f"mlp.{s}_proj.weight", 8192, 1024) for s in ("gate", "up")]
                    ),
                    down=read(p + "mlp.down_proj.weight", 1024, 8192),
                )
            )
        if tensors:
            raise ValueError("Unexpected assistant tensors")
        mx.eval(self.layers, self.pre, self.post, self.norm, self.head)

        layers = [
            [
                *a["q"],
                *a["o"],
                *a["gate_up"],
                *a["down"],
                a["inp"],
                a["post"],
                a["pre_ff"],
                a["post_ff"],
                a["scalar"],
                a["q_norm"],
            ]
            for a in self.layers
        ]
        self.core = ext.AssistantCore([*self.pre, self.norm], layers, self.reach_budget, turbo)

    def absorb(self, caches, features, lengths):
        if features.shape != (sum(lengths), HIDDEN):
            raise ValueError("Invalid target hidden states for assistant")
        end = 0
        for cache, n in zip(caches, lengths, strict=True):
            end += n
            cache.offset += n
            cache.hidden = mx.take(features, mx.array([end - 1]), axis=0)

    def context(self, cache, count):
        if (
            cache.offset != cache.kv.offset
            or not 0 <= count <= 8
            or cache.offset + count + 1 > LIMIT
        ):
            raise ValueError("Inconsistent Assistant positions")
        return cache.offset, self.target.paged_kv(cache.kv)

    def project(self, x, weight):
        bits = self.recipe["head" if weight is self.head else "body"]
        return mx.quantized_matmul(x, *weight, transpose=True, group_size=64, bits=bits)

    def rank(self, logits):
        if self.token_ids is not None:
            ids, scores = self.ext.rank_subset(logits, False)
            return mx.take(self.token_ids, ids), scores
        return self.ext.rank_draft(logits)

    @staticmethod
    def sealed(planes):
        return len(planes) == 8 and planes[4].dtype == planes[5].dtype == mx.int8

    def step(self, ids, previous, context):
        """All rows are candidates of one request, never independent histories."""
        offset, planes = context
        size = ids.size
        if size not in (1, 2, 3):
            raise ValueError("Expected one to three queries of one draft context")
        if self.sealed(planes):
            hidden = self.core.step(self.target, ids, previous, offset, planes)
            return hidden, self.project(hidden, self.head)

        # Short prompts with no sealed prefix still use chronological BF16 KV.
        def norm(x, w):
            return mx.fast.rms_norm(x, w, 1e-6)

        x = self.project(mx.concatenate([self.target.embed(ids), previous], axis=1), self.pre)
        for i, layer in enumerate(self.layers):
            q = self.project(norm(x, layer["inp"]), layer["q"])
            q = norm(q.reshape(size, 32, 1, -1), layer["q_norm"])
            query = self.ext.rope(q, offset).transpose(2, 1, 0, 3)
            if i < 3:
                att = mx.fast.scaled_dot_product_attention(query, *planes[:2], scale=1.0)
            else:
                if size <= 2:
                    result = self.target.combine_cross([[query, *planes[2:]]])
                else:
                    if len(planes) not in (4, 6):
                        raise ValueError("Unexpected Assistant KV layout")
                    k, v = planes[2:4]
                    split = len(planes) > 4
                    prefix = planes[4:] if split else (k, v)
                    result = self.ext.pages(query, k, v, *prefix, split)
                att = result.reshape(1, -1, 32, 512).transpose(0, 2, 1, 3)
            att = att.transpose(2, 1, 0, 3)
            x = x + norm(self.project(att.reshape(size, -1), layer["o"]), layer["post"])
            g, u = mx.split(self.project(norm(x, layer["pre_ff"]), layer["gate_up"]), 2, axis=1)
            y = self.project(self.ext.geglu(g, u), layer["down"])
            if i == 0:
                mx.async_eval(y)
            x = (x + norm(y, layer["post_ff"])) * layer["scalar"]
        hidden = norm(x, self.norm)
        return hidden, self.project(hidden, self.head)

    def branches(self, cache, token, capacity):
        """Spend the last few rows on a spine and sibling leaves."""
        depth = min(3, capacity - 1)
        if not 1 <= depth < capacity < 8:
            raise ValueError("Expected room for at least one proposal")
        context = self.context(cache, depth)
        previous = cache.hidden
        ranks = [[], [], []]
        checks = []
        ids = mx.array([token], mx.int32)
        for j in range(depth):
            hidden, logits = self.step(ids, previous, context)
            words, scores = self.rank(logits)
            checks.append(mx.all(mx.isfinite(scores)))
            ids = words[:, 0]
            for i, rank in enumerate(ranks):
                rank.append(words[:, i])
            if j + 1 < depth:
                previous = self.project(hidden, self.post)
        ids = mx.concatenate([x for rank in ranks for x in rank])
        finite = mx.all(mx.stack(checks))
        mx.eval(ids, finite)
        if not finite.item():
            raise ArithmeticError("Non-finite draft score")
        words = ids.tolist()[: capacity - 1]
        return words, [-1] + [i % depth for i in range(len(words))], {}

    def frontier(self, cache, token, capacity, history, previous):
        search = Search(self.ext, capacity, cache.offset, previous)
        ctx = self.context(cache, min(capacity - 1, 8))
        if self.reach_budget and self.sealed(ctx[1]):
            configure(self.ext, search.impl, previous)
            self.core._propose(
                self.target,
                search.impl,
                token,
                cache.hidden,
                ctx[0],
                ctx[1],
                self.post,
                self.head,
                self.token_ids,
            )
            return search.finish(history)

        def batch(words, state):
            hidden, result = self.step(words, state, ctx)
            ids, raw = self.rank(result)
            return hidden, ids, raw

        width = 3
        root, first, scores = batch(mx.array([token], mx.int32), cache.hidden)
        prior = mx.broadcast_to(self.project(root, self.post), (width, HIDDEN))
        hidden, ids, raw = batch(first[0, :width], prior)
        mx.eval(first, scores, ids, raw)
        live = [k for k, _ in search.expand([()], first.tolist(), scores.tolist())]
        while True:
            selected = search.expand(live, ids.tolist(), raw.tolist())
            if not selected:
                break
            parents = [i for _, i in selected]
            state = self.project(hidden, self.post)
            if parents == list(range(len(live))):
                prior = state
            elif not any(parents):
                prior = mx.broadcast_to(state[:1], (len(parents), HIDDEN))
            else:
                prior = mx.take(state, mx.array(parents, mx.int32), axis=0)
            live = [k for k, _ in selected]
            words = mx.array([k[-1] for k in live], mx.int32)
            hidden, ids, raw = batch(words, prior)
            mx.eval(ids, raw)
        return search.finish(history)
