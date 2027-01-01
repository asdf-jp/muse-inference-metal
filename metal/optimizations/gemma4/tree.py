"""Price an Assistant tree using past commits and current draft scores only.

The fixed scheduling coefficients below are rounded statistics of candidate
ranks on synthetic Japanese dialogues. They do not encode model tensors or
correct any logits. The target draws over the entire vocabulary after
verifying the tree.
"""

# Measured incremental cost of 8, 10, 12, 14 and 16 rows at 16K and 32K.
PRICES = ((0.0, 0.49, 0.62, 1.07, 1.19), (0.0, 0.74, 0.87, 1.52, 1.76))


def credit(history):
    """A bounded adjustment based only on IDs emitted at completed steps."""
    tail = history[-4:]
    delta = sum(tail) - 2.65 * len(tail)
    return 0.06 * max(-1.0, min(1.0, 0.30 * delta))


SIX = (
    -2.459037,
    -1.949695,
    -0.198392,
    0.003304,
    0.20482,
    -0.076582,
    -0.943924,
    -1.07178,
    3.40314,
    3.933281,
    -0.138806,
    0.082409,
    1.424367,
    1.262602,
    -0.478046,
    -0.276718,
    -0.683654,
    -0.336673,
    1.001587,
    0.544441,
    -0.425718,
    -0.214408,
    -0.321352,
    -0.264321,
    0.170652,
    0.092766,
    -0.073243,
    -0.000355,
    0.040218,
    0.190517,
    -0.280487,
    -0.141144,
    0.228352,
    0.022025,
    0.049184,
    -0.067187,
    -0.363784,
    -0.27887,
    -0.174594,
    -0.09478,
    -0.07396,
    -0.44686,
    -0.007042,
    -0.996543,
    -4.764769,
    0.732619,
    -0.001253,
)

SIXTEEN = (
    -2.622541,
    -2.174913,
    -0.25906,
    -0.102614,
    0.285039,
    0.023956,
    -0.748001,
    -0.811733,
    1.087966,
    1.262134,
    -0.146683,
    0.028327,
    0.83236,
    0.420735,
    -0.713678,
    -0.560755,
    -0.962167,
    -0.481116,
    -0.746419,
    -0.983766,
    -0.649456,
    -0.405614,
    -0.250953,
    -0.132917,
    0.189179,
    -0.079287,
    -0.200976,
    -0.091985,
    0.041222,
    0.163257,
    -0.227938,
    -0.133528,
    -0.449731,
    -0.750766,
    -0.117001,
    -0.267206,
    -0.227418,
    -0.650401,
    2.410369,
    3.099869,
    2.082982,
    1.826768,
    0.350535,
    0.233122,
    1.01441,
    1.068718,
    -0.1638,
    0.432236,
    -0.179284,
    -0.090897,
    -0.069371,
    -0.465726,
    0.056171,
    -0.868068,
    -5.084942,
    0.681299,
    0.205268,
)

# Extra milliseconds above an 8-row target and marginal later draft costs.
COST = (0.0, 0.42, 0.62, 0.74, 0.74, 1.28, 1.58, 1.74, 1.74)
LATER = (0.771, 0.836, 1.009)


def configure(ext, tree, history):
    tree.plan(ext.PathBudget(SIX, SIXTEEN, COST, LATER, 0.20 * credit(history)))


class Search:
    """A single target block, including the pending (already sampled) ID."""

    def __init__(self, ext, capacity, offset, previous):
        fraction = max(-0.5, (offset - 16384) / 16384)
        costs = [a + fraction * (b - a) for a, b in zip(*PRICES, strict=True)]
        self.impl = ext.LeanTree(
            capacity, costs, 0.5 * credit(previous), [0.35, 0.40, 0.125, 0.055]
        )

    def expand(self, paths, words, logits):
        return [(tuple(path), i) for path, i in self.impl.expand(paths, words, logits)]

    def finish(self, history):
        ids, parents, spine, queries, stages, votes = self.impl.finish(history)
        return ids, parents, dict(spine=spine, draft_rows=queries, stages=stages, lookup=votes)
