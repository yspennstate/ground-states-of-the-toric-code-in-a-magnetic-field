"""More pictures of the leading-order charge-flux problem of the paper (written to ../figs).

H = -sum_{r ~ r'} s(r,r') |r'><r|  on a (2L)x(2L) piece of Z^2 + (1/2,1/2), with a well u on the four points
around the origin; s = -1 on the bonds which cross the half line from the origin to the right (units t = 1).
"""
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figs")


def lattice(L, flux, u):
    side = 2 * L
    coord = np.arange(side) - L + 0.5
    index = np.arange(side * side).reshape(side, side)          # index[ix, iy]
    rows, cols, vals = [], [], []
    for a, b, sign in ((index[:-1, :], index[1:, :], np.ones((side - 1, side))),
                       (index[:, :-1], index[:, 1:], np.ones((side, side - 1)))):
        if flux and a.shape == (side, side - 1):                 # vertical bonds crossing y = 0 with x > 0
            sign = np.where((coord[:, None] > 0) & (coord[:-1][None, :] < 0) & (coord[1:][None, :] > 0), -1.0, 1.0)
        rows += [a.ravel(), b.ravel()]
        cols += [b.ravel(), a.ravel()]
        vals += [-sign.ravel(), -sign.ravel()]
    x, y = np.meshgrid(coord, coord, indexing="ij")
    well = np.where((np.abs(x) < 1) & (np.abs(y) < 1), -u, 0.0).ravel()
    rows.append(index.ravel())
    cols.append(index.ravel())
    vals.append(well)
    h = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))).tocsr()
    return h, x.ravel(), y.ravel()


def low(L, flux, u, k=1):
    h, x, y = lattice(L, flux, u)
    e, v = eigsh(h, k=k, which="SA", tol=1e-10, v0=np.ones(h.shape[0]) / np.sqrt(h.shape[0]) +
                 1e-3 * np.cos(np.arange(h.shape[0])))
    order = np.argsort(e)
    return e[order], v[:, order], x, y


def tex(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(body)


def heat(name, L, flux, u, show=9):
    """Grey squares for |psi|^2 on the central 2*show sites, scaled to its largest value."""
    e, v, x, y = low(L, flux, u, k=6)
    ground = e < e[0] + 1e-7
    density = (np.abs(v[:, ground]) ** 2).sum(axis=1) / ground.sum()
    keep = (np.abs(x) < show) & (np.abs(y) < show)
    top = density[keep].max()
    cells = "".join("\\fill[black!%d] (%.1f,%.1f) rectangle ++(1,1);" % (round(100 * d / top), a - 0.5, b - 0.5)
                    for a, b, d in zip(x[keep], y[keep], density[keep]) if round(100 * d / top) > 0)
    tex(name, "\\begin{tikzpicture}[scale=0.24]\n%s\n\\draw (-%d,-%d) rectangle (%d,%d);\n"
              "\\draw[thick] (0,0) circle (0.45);\n\\end{tikzpicture}\n" % (cells, show, show, show, show))
    print(name, "lowest level", e[0], "degeneracy", int(ground.sum()))


def lines(name, options, series):
    body = "\n".join("\\addplot[%s] coordinates {%s};\n\\addlegendentry{%s}"
                     % (style, "".join("(%.5g,%.6g)" % p for p in pts), label) for style, label, pts in series)
    tex(name, "\\begin{tikzpicture}\n\\begin{axis}[width=0.76\\textwidth,height=5.6cm,"
              "legend style={font=\\footnotesize},%s]\n%s\n\\end{axis}\n\\end{tikzpicture}\n" % (options, body))


def level_lines():
    """cos k1 + cos k2 = c inside the zone [-pi, pi]^2, in units of pi."""
    paths = ["(1,0)--(0,1)--(-1,0)--(0,-1)--cycle"]
    for c in (0.5, 1.0, 1.5):
        points = []
        for i in range(73):
            angle = 2 * np.pi * i / 72
            lo, hi = 0.0, np.pi / max(abs(np.cos(angle)), abs(np.sin(angle)))
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if np.cos(mid * np.cos(angle)) + np.cos(mid * np.sin(angle)) > c:
                    lo = mid
                else:
                    hi = mid
            points.append((lo * np.cos(angle) / np.pi, lo * np.sin(angle) / np.pi))
        paths.append("--".join("(%.3f,%.3f)" % p for p in points))
        for sx in (-1, 1):                                   # the level -c sits around the corners
            for sy in (-1, 1):
                quarter = [(sx * (1 - x), sy * (1 - y)) for x, y in points if x >= -1e-9 and y >= -1e-9]
                paths.append("--".join("(%.3f,%.3f)" % p for p in quarter))
    body = "".join("\\draw %s;\n" % p for p in paths)
    tex("level.tex", "\\begin{tikzpicture}[scale=2.4]\n\\draw[thick] (-1,-1) rectangle (1,1);\n" + body +
        "\\node[below] at (-1,-1) {\\small$-\\pi$}; \\node[below] at (1,-1) {\\small$\\pi$};\n"
        "\\node[below] at (0,-1) {\\small$k_1$}; \\node[left] at (-1,0) {\\small$k_2$};\n\\end{tikzpicture}\n")


def main():
    level_lines()
    heat("density_free.tex", 20, False, 0.0)
    heat("density_sign.tex", 20, True, 0.0)
    heat("density_bound.tex", 20, True, 2.0)

    # radial profile of the lowest state, with the sign, for three wells
    series = []
    for u, style, label in ((1.0, "black!55", "$u=t$"), (1.5, "black,dashed", "$u=1.5t$"), (2.5, "black,thick", "$u=2.5t$")):
        e, v, x, y = low(30, True, u, k=6)
        ground = e < e[0] + 1e-7
        density = (np.abs(v[:, ground]) ** 2).sum(axis=1) / ground.sum()
        r = np.hypot(x, y)
        shells = [(k + 0.5, density[(r >= k) & (r < k + 1)].sum()) for k in range(20)]
        series.append((style, label, [(a, max(b, 1e-12)) for a, b in shells]))
    lines("profile.tex", "ymode=log,xlabel={distance $|r|$},ylabel={probability in the shell},legend pos=south west",
          series)

    # lowest levels as a function of the well
    depths = [0.25 * i for i in range(17)]
    levels = [low(30, True, u, k=6)[0] for u in depths]
    series = [("black,thick", "lowest level", [(u, e[0]) for u, e in zip(depths, levels)]),
              ("black!55,dashed", "third level", [(u, e[2]) for u, e in zip(depths, levels)]),
              ("black,dotted", "bulk edge $-4t$", [(0, -4.0), (4, -4.0)])]
    lines("levels.tex", "xlabel={depth $u/t$},ylabel={energy$/t$},legend pos=south west", series)

    # lowest energy as the phase on the cut goes from 0 (no sign) to pi (the sign) and back
    L = 16
    h0, x, y = lattice(L, False, 0.0)
    upper = h0.tocoo()
    cross = (x[upper.row] > 0) & (np.abs(y[upper.row] - y[upper.col]) == 1) & (y[upper.row] * y[upper.col] < 0)
    angles = [np.pi * i / 12 for i in range(25)]
    series = []
    for u, style in ((1.0, "black!55,thick"), (1.5, "black,dashed,thick"), (2.0, "black,thick")):
        well = np.where((np.abs(x) < 1) & (np.abs(y) < 1), -u, 0.0)
        values = []
        for theta in angles:
            data = upper.data.astype(complex)
            turn = np.where(y[upper.row] < 0, np.exp(1j * theta), np.exp(-1j * theta))
            data = np.where(cross, data * turn, data)
            data = np.where(upper.row == upper.col, well[upper.row], data)
            h = coo_matrix((data, (upper.row, upper.col)), shape=h0.shape).tocsr()
            assert abs(h - h.getH()).max() < 1e-12
            e = eigsh(h, k=1, which="SA", tol=1e-10, v0=np.ones(h.shape[0], dtype=complex),
                      return_eigenvectors=False)
            values.append((theta / np.pi, float(e[0]) + 4.0))
        assert max(values, key=lambda p: p[1])[0] == 1.0
        series.append((style, "$u=%gt$" % u, values))
    lines("flux.tex", "xlabel={phase on the cut$/\\pi$},ylabel={$E_0+4t$ (units of $t$)},legend style={at={(0.5,0.03)},anchor=south},"
          "xtick={0,0.5,1,1.5,2}", series)

    # depth at which the level leaves the edge, by box size
    points = []
    for L in (6, 8, 12, 16, 24, 32, 48):
        lo, hi = 0.0, 4.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if low(L, True, mid)[0][0] < -4.0:
                hi = mid
            else:
                lo = mid
        points.append((L, hi))
        print("L", L, "critical depth", hi, flush=True)
    lines("critical.tex", "xlabel={box half-width $L$},ylabel={depth where $E_0$ crosses $-4t$},legend pos=north east",
          [("black,mark=*", "with the sign", points)])


if __name__ == "__main__":
    main()
