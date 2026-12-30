"""Static charges in the toric code with field h only (g = 0): dual transverse-field Ising model on a 4x4 torus.

H = sum_p (1 - tau^x_p)/2 - h sum_{<pq>} eta_pq tau^z_p tau^z_q, with eta = -1 on the bonds crossed by strings which
join the static charges (the vertices of the original lattice). Second to fourth order perturbation theory predicts an
energy 5 h^4 per static charge, i.e. E(two far charges) - E(none) = 10 h^4 + O(h^6).
"""
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.special import ellipkm1

L = 4
N = L * L


def site(i, j):
    return (i % L) * L + (j % L)


def ground(flipped, h):
    """flipped: set of dual bonds (p, q) with the sign of the coupling reversed."""
    states = np.arange(2 ** N)
    spins = [1 - 2 * ((states >> k) & 1) for k in range(N)]
    diagonal = np.zeros(2 ** N)
    for i in range(L):
        for j in range(L):
            for bond in ((site(i, j), site(i + 1, j)), (site(i, j), site(i, j + 1))):
                sign = -1.0 if bond in flipped or bond[::-1] in flipped else 1.0
                diagonal -= h * sign * spins[bond[0]] * spins[bond[1]]
    rows, cols, vals = [states], [states], [diagonal + N / 2]
    for k in range(N):
        rows.append(states)
        cols.append(states ^ (1 << k))
        vals.append(np.full(2 ** N, -0.5))
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    return float(eigsh(matrix, k=1, which="SA", tol=1e-13, v0=np.ones(2 ** N), return_eigenvectors=False)[0])


def string(vertex_path):
    """Dual bonds crossed by a path of the original lattice; vertex (i,j) sits at the corner of plaquette (i,j)."""
    bonds = set()
    for (i, j), (k, l) in zip(vertex_path, vertex_path[1:]):
        if k == i + 1:                      # step in the first direction, from vertex (i,j) to (i+1,j)
            bonds ^= {(site(i, j - 1), site(i, j))}
        else:                               # step in the second direction
            bonds ^= {(site(i - 1, j), site(i, j))}
    return bonds


def figure_file(name, options, series, extra=""):
    body = "".join("\\addplot[%s] coordinates {%s};\n\\addlegendentry{%s}\n"
                   % (style, "".join("(%.5g,%.6g)" % p for p in points), label) for style, label, points in series)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", name)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\\begin{tikzpicture}\n\\begin{axis}[width=0.76\\textwidth,height=5.6cm,"
                     "legend style={font=\\footnotesize},%s]\n%s%s\\end{axis}\n\\end{tikzpicture}\n"
                     % (options, body, extra))


def binding_energy(u, g=1.0):
    """Solve u * G(E) = 1 for the lattice Green function G of hopping g on Z^2 at distance E below the band."""
    lo, hi = -60.0, np.log(u + 1.0)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        energy = np.exp(mid)
        w = energy + 4 * g
        value = u * 2 / (np.pi * w) * ellipkm1(energy * (energy + 8 * g) / w ** 2)
        if value > 1:
            lo = mid
        else:
            hi = mid
    return float(np.exp(lo))


def main():
    paths = {"adjacent": [(0, 0), (1, 0)], "distance 2": [(0, 0), (1, 0), (2, 0)],
             "far": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]}
    hs = [0.02, 0.035, 0.05, 0.065, 0.08, 0.1, 0.115, 0.13]
    values = {name: [] for name in paths}
    for h in hs:
        e0 = ground(set(), h)
        for name, path in paths.items():
            values[name].append((h, (ground(string(path), h) - e0) / h ** 4))
        print("h=%.3f " % h + "  ".join("%s %.4f" % (name, values[name][-1][1]) for name in paths), flush=True)
    assert abs(values["far"][0][1] - 30) < 1 and abs(values["adjacent"][0][1] - 15) < 0.5
    series = [("black,mark=*", "adjacent", values["adjacent"]), ("black!55,mark=square*", "distance 2", values["distance 2"]),
              ("black,mark=o", "distance $(2,2)$", values["far"])]
    figure_file("static.tex", "xlabel={$h$},ylabel={energy$/h^4$},ymin=0,legend pos=north west,"
                "scaled x ticks=false,xticklabel style={/pgf/number format/fixed}", series,
                "".join("\\draw[dotted] (axis cs:0.02,%d) -- (axis cs:0.13,%d);\n" % (v, v) for v in (15, 20, 30)))
    us = [1.5 + 0.25 * i for i in range(27)]
    exact = [(u, np.log10(binding_energy(u))) for u in us]
    weak = [(u, np.log10(32 * np.exp(-4 * np.pi / u))) for u in us if u <= 5]
    figure_file("well.tex", "xlabel={depth $u/g$},ylabel={$\\log_{10}$ (binding energy$/g$)},legend pos=south east",
                [("black,thick", "lattice Green function", exact), ("black!55,dashed", "weak coupling", weak)])
    print("u/g=2: exact %.4g, formula %.4g" % (binding_energy(2.0), 32 * np.exp(-2 * np.pi)))


if __name__ == "__main__":
    main()
