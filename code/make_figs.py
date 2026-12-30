"""Turn results.json and dynamics.json into TikZ figure files in ../figs."""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figs")


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(body)


def coords(pairs):
    return " ".join(f"({x:.6g},{y:.6g})" for x, y in pairs)


def plot(opts, series):
    lines = [r"\begin{tikzpicture}", r"\begin{axis}[" + opts + "]"]
    for style, pts, label in series:
        lines.append(r"\addplot[" + style + "] coordinates {" + coords(pts) + "};")
        lines.append(r"\addlegendentry{" + label + "}")
    lines += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(lines) + "\n"


def gap_box(res):
    rows = res["box"]
    series = []
    for key, style, label in (("flux_u1.0", "black,mark=*", "with the sign, $u=t$"),
                              ("flux_u0.5", "black,mark=square*", "with the sign, $u=t/2$"),
                              ("noflux_u0.5", "black!55,mark=square,mark options={solid},dashed", "without, $u=t/2$"),
                              ("noflux_u1.0", "black!55,mark=o,mark options={solid},dashed", "without, $u=t$")):
        series.append((style, [(r["L"], r[key]) for r in rows], label))
    write("gap_box.tex", plot(
        "width=0.8\\textwidth,height=6.5cm,xmode=log,xlabel={box half-width $L$},"
        "ylabel={$E_0(L)+4t$ (units of $t$)},legend style={font=\\small},legend pos=north east,"
        "xtick={5,10,20,40,80,120},xticklabels={5,10,20,40,80,120},extra y ticks={0},"
        "extra y tick style={grid=major},scaled y ticks=false", series))


def binding(res):
    rows = res["depth"]
    flux = [(r["u"], max(-r["flux"], 0.0)) for r in rows]
    noflux = [(r["u"], max(-r["noflux"], 0.0)) for r in rows]
    write("binding.tex", plot(
        "width=0.8\\textwidth,height=6cm,xlabel={depth $u/t$ of the attraction},"
        "ylabel={binding energy$/t$},legend pos=north west",
        [("black,thick", flux, "with the sign"), ("black!55,dashed,thick", noflux, "without")]))


def hardy(res):
    pts = [(h["L"], h["constant"]) for h in res["hardy"]]
    write("hardy.tex", plot(
        "width=0.8\\textwidth,height=5cm,xmode=log,ymin=0,xlabel={box half-width $L$},"
        "ylabel={best constant},legend pos=south east,xtick={3,5,10,20,40},xticklabels={3,5,10,20,40}",
        [("black,mark=*", pts, "computed"), ("black!55,dashed", [(3, 1), (40, 1)], "Lemma on rings")]))


def near(dyn):
    t = dyn["times"]
    write("near.tex", plot(
        "width=0.8\\textwidth,height=6cm,xlabel={time $gt$},ylabel={probability of being close},"
        "ymin=0,ymax=1.02,legend pos=north east",
        [("black,thick", list(zip(t, dyn["flux"])), "with the sign"),
         ("black!55,dashed,thick", list(zip(t, dyn["noflux"])), "without")]))


def density(dyn):
    a, b = dyn["density_flux"], dyn["density_noflux"]
    top = max(max(map(max, a)), max(map(max, b)))
    lines = [r"\begin{tikzpicture}[x=0.22cm,y=0.22cm]"]
    for shift, grid, label in ((0, a, "with the sign"), (30, b, "without")):
        n = len(grid)
        for i in range(n):
            for j in range(n):
                shade = int(round(100 * math.sqrt(grid[i][j] / top)))
                if shade > 0:
                    lines.append(f"\\fill[black!{shade}] ({shift + i},{j}) rectangle ++(1,1);")
        lines.append(f"\\draw ({shift},0) rectangle ({shift + n},{n});")
        lines.append(f"\\node[below] at ({shift + n / 2},0) {{{label}}};")
        lines.append(f"\\fill[white] ({shift + n / 2},{n / 2}) circle (1.6pt);")
        lines.append(f"\\draw ({shift + n / 2},{n / 2}) circle (1.6pt);")
    lines.append(r"\end{tikzpicture}")
    write("density.tex", "\n".join(lines) + "\n")


def main():
    res = load("results.json")
    gap_box(res)
    binding(res)
    hardy(res)
    if os.path.exists(os.path.join(HERE, "dynamics.json")):
        dyn = load("dynamics.json")
        near(dyn)
        density(dyn)


if __name__ == "__main__":
    main()
