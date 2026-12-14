"""Small exact-law oracle for sequential speculative verification.

Probabilities are fractions. This enumerator is for proofs and small tests, not
for the timed GPU path. A token is an integer index. Each function returns a
tuple with one probability per token, conditioned on the committed prefix.
"""
from collections import defaultdict
from fractions import Fraction as F


def _distribution(values):
    p = tuple(F(x) for x in values)
    if not p or any(v < 0 for v in p) or sum(p) != 1:
        raise ValueError("Expected a nonempty probability vector with mass one")
    return p


def split_mass(target, draft):
    """Return accepted joint mass and the conditional replacement distribution."""
    p, q = map(_distribution, (target, draft))
    if len(p) != len(q):
        raise ValueError("Target and draft must share a vocabulary")
    # q[x] * min(1, p[x]/q[x]) is defined to be zero at q[x]=0.
    accepted = tuple(min(px, qx) for px, qx in zip(p, q))
    rejected = 1 - sum(accepted)
    if not rejected:
        return accepted, None
    return accepted, tuple((px - keep) / rejected for px, keep in zip(p, accepted))


def exact_sequences(target, draft, limit, k, eos=None):
    """Enumerate complete output probabilities including a terminal EOS.

    k=0 recovers target-only sampling. We marginalize each proposed token
    and its acceptance decision exactly. On rejection discard the rest of the
    block. On full acceptance draw one bonus target token if there is room.
    """
    if type(k) is not int or type(limit) is not int or min(k, limit) < 0:
        raise ValueError("k and limit must be nonnegative integers")
    result = defaultdict(F)

    def visit(prefix, left, mass):
        if len(prefix) == limit or (prefix and prefix[-1] == eos):
            result[prefix] += mass
            return
        p = _distribution(target(prefix))
        if left == 0:
            for i, px in enumerate(p):
                if px:
                    visit(prefix + (i,), k, mass * px)
            return
        q = _distribution(draft(prefix))
        _, replace = split_mass(p, q)
        for i, qx in enumerate(q):
            if not qx:
                continue
            a = min(F(1), p[i] / qx)
            if a:
                visit(prefix + (i,), left - 1, mass * qx * a)
            if a < 1:
                for j, rx in enumerate(replace):
                    if rx:
                        visit(prefix + (j,), k, mass * qx * (1 - a) * rx)

    visit((), k, F(1))
    return dict(result)


def greedy_sequences(target, draft, limit, k, eos=None):
    """Verify a linear draft against the target argmax, breaking ties by ID.

    Returns emitted IDs and a per-round trace of (proposals, accepted).
    Each round reserves space for one target token unless an accepted EOS ends it.
    """
    if type(k) is not int or type(limit) is not int or min(k, limit) < 0:
        raise ValueError("k and limit must be nonnegative integers")
    def choose(fn, prefix):
        p = _distribution(fn(prefix))
        return p.index(max(p))
    prefix, trace = (), []
    while len(prefix) < limit:
        proposed = ()
        for _ in range(min(k, limit - len(prefix) - 1)):
            d = choose(draft, prefix + proposed)
            proposed += (d,)
            if d == eos:
                break
        count = 0
        for d in proposed:
            selected = choose(target, prefix)
            prefix += (selected,)
            count += int(d == selected)
            if selected != d or selected == eos:
                break
        else:
            prefix += (choose(target, prefix),)
        trace.append((len(proposed), count))
        if prefix[-1] == eos:
            break
    return prefix, trace
