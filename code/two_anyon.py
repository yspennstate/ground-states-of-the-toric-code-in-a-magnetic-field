"""Effective two-anyon problem of the toric code in a field (leading order).

One charge at x (vertex of Z^2) and one flux at y (plaquette). In the relative
coordinate r = y - x, at total momentum (0,0), both hoppings move r by one unit:
    H = -t * sum_nn sigma(r, r') |r'><r|,   t = g + h,
with sigma = -1 on the bonds crossing one half-line from the origin when the
mutual statistics is fermionic (the true toric code) and +1 everywhere for the
comparison problem with bosonic mutual statistics. An attractive well of depth
u on the four positions adjacent to the origin models the short-range
interaction. Positions of r are (i+1/2, j+1/2); the box is |r|_inf <= L - 1/2.

Outputs results.json: the gap below the continuum threshold -4t of the lowest
level as a function of the box size and of u, for both statistics.
Only numpy and scipy sparse matrices; the largest matrix is 4 L^2 = 160000.
"""
import ctypes
import json
import os
import sys


def polite():
    """Below-normal priority without Windows power throttling; one BLAS thread."""
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    if os.name != "nt":
        os.nice(10)
        return

    class Throttle(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    me = k32.GetCurrentProcess()
    k32.SetPriorityClass(me, 0x4000)
    state = Throttle(1, 1, 0)
    k32.SetProcessInformation(me, 4, ctypes.byref(state), ctypes.sizeof(state))


polite()

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def lattice(L):
    c = np.arange(-L, L) + 0.5
    X, Y = np.meshgrid(c, c, indexing="ij")
    return X, Y


def hamiltonian(L, u=0.0, flux=True, t=1.0):
    n = 2 * L
    idx = np.arange(n * n).reshape(n, n)
    X, Y = lattice(L)
    rows, cols, vals = [], [], []
    # bonds along the first axis
    a, b = idx[:-1, :].ravel(), idx[1:, :].ravel()
    s = np.ones(a.size)
    rows.append(a); cols.append(b); vals.append(-t * s)
    # bonds along the second axis; the cut is the half line X>0, Y=0
    a, b = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    s = np.ones(a.size)
    if flux:
        xm = X[:, :-1].ravel()
        ym = Y[:, :-1].ravel()
        s[(xm > 0) & (np.abs(ym + 0.5) < 1e-9)] = -1.0
    rows.append(a); cols.append(b); vals.append(-t * s)
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(vals)
    H = sp.coo_matrix((v, (r, c)), shape=(n * n, n * n))
    H = H + H.T
    well = ((np.abs(X) < 1) & (np.abs(Y) < 1)).ravel()
    H = H - sp.diags(u * well.astype(float))
    return H.tocsc()


def lowest(L, u, flux, t=1.0, shift=None):
    """Lowest level by shift-invert; `shift` must lie below it (close is fast)."""
    H = hamiltonian(L, u=u, flux=flux, t=t)
    if shift is None:
        shift = -4.0 * t - u - 0.05
    w = eigsh(H, k=1, sigma=shift, which="LM", return_eigenvectors=False)
    return float(w[0])


def hardy_weight(L):
    X, Y = lattice(L)
    r = np.maximum(np.abs(X), np.abs(Y))
    n = np.rint(r - 0.5)
    return 4 * np.sin(np.pi / (16 * n + 8)) ** 2


def hardy_constant(L):
    """Smallest eigenvalue of (kinetic form with half flux) relative to the weight."""
    H = hamiltonian(L, flux=True)
    n = 2 * L
    idx = np.arange(n * n).reshape(n, n)
    # kinetic form sum over bonds |psi_a - s psi_b|^2: diagonal = degree
    deg = np.asarray((abs(H) > 0).sum(axis=1)).ravel()
    Q = sp.diags(deg.astype(float)) + H
    W = sp.diags(hardy_weight(L).ravel())
    w, _ = eigsh(Q.tocsc(), k=1, M=W.tocsc(), sigma=0.0, which="LM")
    assert idx.size == deg.size
    return float(w[0])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
    out = {"threshold": -4.0}

    def save():
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)

    out["box"] = []
    last = {}
    for L in [5, 10, 20, 40, 80]:
        row = {"L": L}
        for u in (0.0, 0.5, 1.0):
            for name, flux in (("flux", True), ("noflux", False)):
                key = f"{name}_u{u}"
                # the level decreases with L; 0.3 t below the previous box is safe
                # for the small boxes, and much less is needed once L >= 20
                margin = 0.3 if L <= 20 else 0.02
                row[key] = lowest(L, u, flux, shift=last[key] - margin if key in last else None) + 4.0
                last[key] = row[key] - 4.0
        out["box"].append(row)
        save()
        print({k: float(f"{v:.6g}") for k, v in row.items()}, flush=True)
    out["depth"] = []
    prev = {}
    for k in range(25):
        u = 0.25 * k
        row = {"u": u}
        for name, flux in (("flux", True), ("noflux", False)):
            # raising u by 0.25 lowers the level by at most 0.25
            e = lowest(40, u, flux, shift=prev[name] - 0.26 if name in prev else None)
            prev[name] = e
            row[name] = e + 4.0
        out["depth"].append(row)
        save()
        print(u, round(row["flux"], 5), round(row["noflux"], 5), flush=True)
    out["hardy"] = []
    for L in [3, 5, 10, 20, 40]:
        out["hardy"].append({"L": L, "constant": hardy_constant(L)})
        save()
        print(out["hardy"][-1], flush=True)


if __name__ == "__main__":
    main()
