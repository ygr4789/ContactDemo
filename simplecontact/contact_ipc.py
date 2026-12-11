"""IPC (Li et al. 2020) barrier energy — for the mini-IPC comparison.

    b(d) = −κ (d − d̂)² ln(d / d̂),   0 < d < d̂

The original IPC takes squared distances d², d̂² (IPC src/Utils/BarrierFunctions.hpp:56 b_C2).
Here it is applied to d itself so it uses the same "distance" variable as OGC (same shape, only the scale differs).

Contact set: IPC uses all primitive pairs (PP/PE/PT, duplicates merged) within radius d̂ (OGC paper Eq. 3).
  → this implementation uses the same candidate list as OGC but only removes feature duplicates, "without the block check"
    (the method branch in collision.py). So the only differences from OGC are 'block check or not + activation function + radius'.
"""
import warp as wp


@wp.func
def ipc_activation(d: float, dhat: float, kappa: float):
    """Returns: (db/dd, d²b/dd²)."""
    if d >= dhat:
        return 0.0, 0.0
    dd = wp.max(d, 1.0e-9)
    a = dd - dhat
    L = wp.log(dd / dhat)
    g = -kappa * (2.0 * a * L + a * a / dd)
    h = -kappa * (2.0 * L + 4.0 * a / dd - a * a / (dd * dd))
    return g, wp.max(h, 0.0)


def kappa_matching_ogc(k_c, r, dhat):
    """Choose κ for a fair comparison: IPC force (d = d̂/2) = OGC force (d = r/2).
    OGC: |g'(r/2)| = k_c r/2,  IPC: |b'(d̂/2)| = κ d̂ (ln2 + 1/2)."""
    import math
    return k_c * r / 2.0 / (dhat * (math.log(2.0) + 0.5))
