"""Exact test, with both fields on, that a static charge first acts at order h^4.

Toric code on a small patch of the square lattice whose boundary absorbs charges: vertices (i,j), i < NX, j < NY,
every edge with an end among them (17 qubits for 3 x 2), and every plaquette with a corner among them, restricted to
those edges. H = sum_v (1 - q_v A_v)/2 + sum_p (1 - B_p)/2 - g sum sigma^z - h sum sigma^x. The difference D of the
ground energies with q_0 = -1 and q_0 = 1 is computed; the paper predicts D = c(g) h^4 + ..., with c(0) = 5.
"""
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

NX, NY = 3, 2


def lattice():
    vertices = [(i, j) for i in range(NX) for j in range(NY)]
    edges = {}
    stars = []
    for i, j in vertices:
        star = []
        for edge in (((i, j), 0), ((i - 1, j), 0), ((i, j), 1), ((i, j - 1), 1)):     # (tail, direction)
            star.append(edges.setdefault(edge, len(edges)))
        stars.append(star)
    plaquettes = []
    for i in range(-1, NX):
        for j in range(-1, NY):
            sides = [((i, j), 0), ((i, j + 1), 0), ((i, j), 1), ((i + 1, j), 1)]
            inside = [edges[s] for s in sides if s in edges]
            if inside:
                plaquettes.append(inside)
    return len(edges), stars, plaquettes


def ground(g, h, source, start=None):
    n, stars, plaquettes = lattice()
    states = np.arange(2 ** n)
    spin = [1.0 - 2.0 * ((states >> k) & 1) for k in range(n)]
    diagonal = np.full(2 ** n, (len(stars) + len(plaquettes)) / 2.0)
    for p in plaquettes:
        diagonal -= 0.5 * np.prod([spin[k] for k in p], axis=0)
    for k in range(n):
        diagonal -= g * spin[k]
    rows, cols, vals = [states], [states], [diagonal]
    for v, star in enumerate(stars):
        rows.append(states)
        cols.append(states ^ sum(1 << k for k in star))
        vals.append(np.full(2 ** n, 0.5 if source and v == 0 else -0.5))
    for k in range(n):
        rows.append(states)
        cols.append(states ^ (1 << k))
        vals.append(np.full(2 ** n, -h))
    matrix = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(2 ** n, 2 ** n)).tocsr()
    v0 = np.ones(2 ** n) if start is None else start
    e, v = eigsh(matrix, k=1, which="SA", tol=1e-13, v0=v0)
    return float(e[0]), v[:, 0]


def main():
    print("qubits", lattice()[0], "plaquettes", len(lattice()[2]), flush=True)
    hs = [0.04, 0.06, 0.08, 0.1, 0.13]
    series = []
    for g, style, mark in ((0.0, "black", "*"), (0.1, "black!55", "square*"), (0.2, "black", "o")):
        points = []
        for h in hs:
            plain, _ = ground(g, h, False)
            sourced, _ = ground(g, h, True)
            points.append((h, (sourced - plain) / h ** 4))
        slope = np.log(points[1][1] * hs[1] ** 4 / (points[0][1] * hs[0] ** 4)) / np.log(hs[1] / hs[0])
        print("g=%.2f  D/h^4: %s   log slope at small h: %.3f"
              % (g, " ".join("%.4f" % y for _, y in points), slope), flush=True)
        assert abs(slope - 4) < 0.2
        series.append((style, mark, g, points))
    body = "".join("\\addplot[%s,mark=%s] coordinates {%s};\n\\addlegendentry{$g=%g$}\n"
                   % (style, mark, "".join("(%.3f,%.5g)" % p for p in points), g) for style, mark, g, points in series)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "source.tex")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\\begin{tikzpicture}\n\\begin{axis}[width=0.76\\textwidth,height=5.6cm,xlabel={$h$},"
                     "ylabel={$D/h^4$},ymin=0,legend pos=south east,legend style={font=\\footnotesize},"
                     "scaled x ticks=false,xticklabel style={/pgf/number format/fixed}]\n" + body +
                     "\\end{axis}\n\\end{tikzpicture}\n")


if __name__ == "__main__":
    main()
