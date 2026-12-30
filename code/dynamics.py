"""Leading-order dynamics of a charge and a flux prepared next to each other.

With equal fields g = h = 1 (time in units of 1/g) the pair (x, y) splits into
total momentum P and relative position r = y - x. At fixed P the relative
motion is a hopping on the shifted square lattice with amplitude
2|cos(P_j/2)| along axis j, and with the half flux at r = 0. The probability of
finding the two within distance 3/2 is the average over P.

The comparison curve removes the mutual sign (bosonic statistics).
Writes dynamics.json: times, p_near with and without the sign, and the two
densities in r (momentum averaged) at the last time.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import two_anyon  # noqa: E402  (sets priority and thread count before numpy)
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import expm_multiply  # noqa: E402

L = 34
NP = 12          # momenta per direction; |cos(P/2)| takes NP/2 values
TIMES = np.linspace(0.0, 8.0, 41)


def axis_hopping(flux, axis):
    """Sparse adjacency of bonds along one axis, with the sign for the flux."""
    both = two_anyon.hamiltonian(L, flux=flux, t=-1.0).tocoo()
    n = 2 * L
    keep = (np.abs(both.row // n - both.col // n) == 1) if axis == 0 else (both.row // n == both.col // n)
    return sp.coo_matrix((both.data[keep], (both.row[keep], both.col[keep])), shape=both.shape).tocsr()


def run(flux):
    X, Y = two_anyon.lattice(L)
    near = ((np.abs(X) < 2) & (np.abs(Y) < 2)).ravel()
    start = ((np.abs(X - 0.5) < 0.1) & (np.abs(Y - 0.5) < 0.1)).ravel().astype(complex)
    ax, ay = axis_hopping(flux, 0), axis_hopping(flux, 1)
    half = NP // 2
    amps = [2 * np.cos(np.pi * (k + 0.5) / NP) for k in range(half)]
    p_near = np.zeros(TIMES.size)
    last = np.zeros(start.size)
    for i, tx in enumerate(amps):
        for j, ty in enumerate(amps):
            H = -(tx * ax + ty * ay)
            psi = expm_multiply(-1j * H.tocsc(), start, start=TIMES[0], stop=TIMES[-1], num=TIMES.size)
            prob = np.abs(psi) ** 2
            p_near += prob[:, near].sum(axis=1)
            last += prob[-1]
        print("flux", flux, "row", i, flush=True)
    return p_near / half ** 2, (last / half ** 2).reshape(2 * L, 2 * L)


def main():
    out = {"times": TIMES.tolist(), "L": L}
    for name, flux in (("flux", True), ("noflux", False)):
        p, dens = run(flux)
        out[name] = p.tolist()
        c = slice(L - 12, L + 12)
        out["density_" + name] = dens[c, c].tolist()
        out["norm_" + name] = float(dens.sum())
    with open(sys.argv[1] if len(sys.argv) > 1 else "dynamics.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("done", out["norm_flux"], out["norm_noflux"])


if __name__ == "__main__":
    main()
