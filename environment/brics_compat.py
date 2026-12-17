"""BRICS environment-type compatibility table.

Extracted from mpo_plan/environment/base_environment.py so we can port the
lightweight chemistry ops without pulling in the full MPO base class.

`(a, b) ∈ pairs` means BRICS environment types `a` and `b` can be joined by
BRICS rules. Used for action masking (only offer swaps whose incoming
fragment's dummy label is compatible with the kept-side attachment env).
"""

_BRICS_COMPAT_PAIRS = frozenset({
    (1, 2), (1, 3), (1, 5), (1, 10),
    (3, 4), (3, 13), (3, 14), (3, 15), (3, 16),
    (4, 5), (4, 11),
    (5, 12), (5, 13), (5, 14), (5, 15), (5, 16),
    (6, 13), (6, 14), (6, 15), (6, 16),
    (7, 7),
    (8, 9), (8, 10), (8, 13), (8, 14), (8, 15), (8, 16),
    (9, 13), (9, 14), (9, 15), (9, 16),
    (10, 13), (10, 14), (10, 15), (10, 16),
    (11, 13), (11, 14), (11, 15), (11, 16),
    (13, 14), (13, 15), (13, 16),
    (14, 16),
    (15, 16),
})


def _build() -> dict:
    d: dict = {}
    for a, b in _BRICS_COMPAT_PAIRS:
        d.setdefault(a, set()).add(b)
        d.setdefault(b, set()).add(a)
    return d


BRICS_COMPAT: dict = _build()
