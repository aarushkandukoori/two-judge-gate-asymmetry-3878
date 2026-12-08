"""Entry point: threshold sweep for a toy two-judge labeling setup.

Toy illustration on synthetic data only. Inspired by Huang et al.,
Curating Merchant-Matching Training Data with Two Confidence-Gated Local
LLM Judges (arXiv:2609.33878). It does not use any real data and does not
reproduce any number from that paper.

Runs on the Python 3 standard library alone:  python3 src/run_demo.py
(or bash run.sh). If matplotlib is installed it draws the figure; otherwise
a built-in PNG writer does. results.json is identical either way.
Writes results/results.json and results/figure.png under the repo root.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from toy_judges import NONE, simulate, evaluate  # noqa: E402
import png_plot  # noqa: E402

try:  # optional: nicer figure if available
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # ImportError or a broken install
    plt = None

SEED = 7
N_QUERIES = 4000
TAU_LO, TAU_HI = 0.5, 0.9                      # thresholds in the summary
TAUS = [round(0.05 * i, 2) for i in range(20)]  # sweep grid 0.00 .. 0.95
OUT_DIR = os.path.join(os.path.dirname(HERE), "results")
TITLE = ("Toy two-judge gating on synthetic data "
         f"({N_QUERIES} queries, seed {SEED})")


def sweep(gold, judges):
    """Evaluate every grid value as both thresholds.

    Positive labels depend only on the selection threshold and negative
    labels only on the abstention threshold, so one pass covers both curves.
    """
    return [evaluate(gold, judges, t, t) for t in TAUS]


def bar_data(rows):
    """Every other grid point, to keep bars readable."""
    idx = list(range(0, len(TAUS), 2))
    return ([TAUS[i] for i in idx],
            [rows[i]["false_nm_native"] for i in idx],
            [rows[i]["false_nm_gate"] for i in idx])


def make_figure_mpl(rows, path):
    """Two panels with matplotlib: purity curves, stacked false no-match."""
    pos_p = [r["pos_purity"] for r in rows]
    neg_p = [r["neg_purity"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.2))

    ax1.plot(TAUS, pos_p, "k-o", ms=3,
             label="positive labels (vs selection threshold)")
    ax1.plot(TAUS, neg_p, "k--s", ms=3, mfc="white",
             label="no-match labels (vs abstention threshold)")
    ax1.set_xlabel("confidence threshold")
    ax1.set_ylabel("label purity")
    ax1.set_title("Purity of agreed labels", fontsize=10)
    ax1.legend(fontsize=7, loc="lower left")
    ax1.grid(alpha=0.3)

    x, native, gated = bar_data(rows)
    ax2.bar(x, native, width=0.07, color="black",
            label="both judges explicitly abstained")
    ax2.bar(x, gated, width=0.07, bottom=native, color="white",
            edgecolor="black", hatch="///",
            label="a selection was removed by the gate")
    ax2.set_xlabel("abstention threshold")
    ax2.set_ylabel("false no-match labels (count)")
    ax2.set_title("Where false no-match labels come from", fontsize=10)
    ax2.legend(fontsize=7, loc="upper left")
    ax2.grid(alpha=0.3, axis="y")

    fig.suptitle(TITLE, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def nice_step(vmax, target=6):
    """Tick step from {1, 2, 5} x 10^k giving about `target` ticks."""
    if vmax <= 0:
        return 1
    raw = vmax / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * mag >= raw:
            return max(1, m * mag)
    return max(1, 10 * mag)


def make_figure_png(rows, path):
    """Same two panels, drawn with the stdlib-only PNG writer."""
    W, H = 960, 520
    cv = png_plot.Canvas(W, H)
    cv.text(W // 2, 14, TITLE, scale=2, align="center")
    xticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    # Panel 1: purity curves.
    pos_p = [r["pos_purity"] for r in rows]
    neg_p = [r["neg_purity"] for r in rows]
    lo = min(pos_p + neg_p)
    step = 0.05 if 1.0 - max(0.0, lo - 0.02) <= 0.3 else 0.1
    y0 = max(0.0, math.floor((lo - 0.02) / step + 1e-9) * step)
    nt = int(round((1.0 - y0) / step))
    yticks = [round(y0 + k * step, 2) for k in range(nt + 1)]
    ax1 = png_plot.Axes(cv, (80, 70, 450, 420), (-0.05, 1.0),
                        (y0, 1.0 + 0.2 * step))
    ax1.frame(xticks, yticks, "{:.1f}", "{:.2f}")
    p1 = [ax1.to_px(t, p) for t, p in zip(TAUS, pos_p)]
    p2 = [ax1.to_px(t, p) for t, p in zip(TAUS, neg_p)]
    for a, b in zip(p1, p1[1:]):
        cv.line(a[0], a[1], b[0], b[1], width=2)
    for a, b in zip(p2, p2[1:]):
        cv.line(a[0], a[1], b[0], b[1], width=2, dash=5)
    for x, y in p1:
        cv.square(x, y, 3)
    for x, y in p2:
        cv.square(x, y, 3, filled=False)
    ax1.labels("Purity of agreed labels", "confidence threshold",
               "label purity")
    lx = 80
    cv.line(lx, 465, lx + 30, 465, width=2)
    cv.square(lx + 15, 465, 3)
    cv.text(lx + 40, 462, "positive labels (vs selection threshold)")
    cv.line(lx, 483, lx + 30, 483, width=2, dash=5)
    cv.square(lx + 15, 483, 3, filled=False)
    cv.text(lx + 40, 480, "no-match labels (vs abstention threshold)")

    # Panel 2: stacked false no-match counts.
    xs, native, gated = bar_data(rows)
    vmax = max(n + g for n, g in zip(native, gated))
    s2 = nice_step(vmax)
    ymax = s2 * max(1, math.ceil(vmax * 1.1 / s2))
    yticks2 = [k * s2 for k in range(int(round(ymax / s2)) + 1)]
    ax2 = png_plot.Axes(cv, (560, 70, 930, 420), (-0.06, 1.0), (0, ymax))
    ax2.frame(xticks, yticks2, "{:.1f}", "{:.0f}")
    for x, nv, gv in zip(xs, native, gated):
        xl, yb = ax2.to_px(x - 0.035, 0)
        xr, _ = ax2.to_px(x + 0.035, 0)
        _, yn = ax2.to_px(x, nv)
        _, yt = ax2.to_px(x, nv + gv)
        if nv > 0:
            cv.fill(xl, yn, xr, yb, png_plot.BLACK)
        if gv > 0:
            cv.fill(xl, yt, xr, yn, png_plot.WHITE)
            cv.hatch(xl, yt, xr, yn)
            cv.rect(xl, yt, xr, yn)
    ax2.labels("Where false no-match labels come from",
               "abstention threshold", "false no-match labels (count)")
    lx = 560
    cv.fill(lx, 461, lx + 14, 469, png_plot.BLACK)
    cv.text(lx + 22, 462, "both judges explicitly abstained")
    cv.hatch(lx, 479, lx + 14, 487)
    cv.rect(lx, 479, lx + 14, 487)
    cv.text(lx + 22, 480, "a selection was removed by the gate")

    cv.save(path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gold, judges = simulate(N_QUERIES, SEED)
    rows = sweep(gold, judges)

    at = {t: evaluate(gold, judges, t, t) for t in (0.0, TAU_LO, TAU_HI)}
    inverted = evaluate(gold, judges, TAU_LO, TAU_HI)  # abstention > selection
    ordered = evaluate(gold, judges, TAU_HI, TAU_LO)   # abstention <= selection

    results = {
        "n_queries": N_QUERIES,
        "pos_purity_t50": round(at[TAU_LO]["pos_purity"], 4),
        "pos_purity_t90": round(at[TAU_HI]["pos_purity"], 4),
        "n_pos_t50": at[TAU_LO]["n_pos"],
        "n_pos_t90": at[TAU_HI]["n_pos"],
        "neg_purity_t0": round(at[0.0]["neg_purity"], 4),
        "neg_purity_t50": round(at[TAU_LO]["neg_purity"], 4),
        "neg_purity_t90": round(at[TAU_HI]["neg_purity"], 4),
        "false_nm_native": at[0.0]["false_nm_native"],
        "false_nm_gate_t50": at[TAU_LO]["false_nm_gate"],
        "false_nm_gate_t90": at[TAU_HI]["false_nm_gate"],
        "overlap_inverted": inverted["overlap"],
    }
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(OUT_DIR, "figure.png")
    if plt is not None:
        make_figure_mpl(rows, fig_path)
        backend = "matplotlib"
    else:
        make_figure_png(rows, fig_path)
        backend = "built-in PNG writer (matplotlib not installed)"

    print(TITLE)
    no_gold = sum(1 for g in gold if g == NONE) / len(gold)
    print(f"share of queries with no true merchant in pool: {no_gold:.3f}")
    for t in (0.0, TAU_LO, TAU_HI):
        r = at[t]
        print(f"threshold {t:.2f}: positives {r['n_pos']:4d} "
              f"(purity {r['pos_purity']:.4f}), no-match {r['n_neg']:4d} "
              f"(purity {r['neg_purity']:.4f})")
        print(f"    false no-match: native {r['false_nm_native']}, "
              f"gate-induced {r['false_nm_gate']} "
              f"(of which a raw pick was correct: "
              f"{r['false_nm_lost_correct']})")
    print(f"contradictory labels, inverted thresholds "
          f"(sel {TAU_LO}, abs {TAU_HI}): {inverted['overlap']}")
    print(f"contradictory labels, ordered thresholds "
          f"(sel {TAU_HI}, abs {TAU_LO}): {ordered['overlap']}")
    print(f"figure drawn with: {backend}")
    print("wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
