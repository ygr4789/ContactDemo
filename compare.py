"""Comparison table and plots for one scene, from the results written by run.py.

  python compare.py        # menu: pick a scene that has results
Output: results/<scene>/summary.md, results/<scene>/compare.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["dat", "ogc", "ipc"]                    # table / legend order
LABEL = {"ogc": "OGC (isotropic bound)", "dat": "Planar-DAT", "ipc": "IPC (VBD, global CCD)"}
BASE_KEYS = ("t", "ke", "pen", "dmin", "step_ms", "detect_ms", "n_detect", "kept", "truncated", "wall_s",
             "frames_done", "setup_s", "n_verts", "device", "start_from")


def summarize(name, quiet=False):
    root = os.path.join("results", name)
    R = {m: json.load(open(os.path.join(root, m, "metrics.json")))
         for m in METHODS if os.path.exists(os.path.join(root, m, "metrics.json"))}
    if not R:
        raise SystemExit(f"no results under {root}")
    extra = [k for k in next(iter(R.values())) if k not in BASE_KEYS]

    rows = ["| Method | Penetrations (total) | Avg ms/step | Detection ms/step | Detections/step | Kept displacement ratio | Truncated verts/step | Min distance | Wall time s |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m, M in R.items():
        sk = slice(2, None)                                   # the first frames include JIT compilation -> skip
        pen = sum(p for p in M["pen"] if p > 0)               # -1 = frame not checked
        rows.append(f"| {LABEL[m]} | {pen} | {np.mean(M['step_ms'][sk]):.2f} | {np.mean(M['detect_ms'][sk]):.2f} | "
                    f"{np.mean(M['n_detect']):.2f} | {np.mean(M['kept']):.4f} | {np.mean(M['truncated']):.1f} | "
                    f"{np.min(M['dmin']):.2e} | {M['wall_s']:.1f} |")
    md = [f"# {name} comparison", "", *rows, ""]
    for k in extra:
        md.append(f"- `{k}` final value: " + ", ".join(f"{LABEL[m]} = {R[m][k][-1]:.3f}" for m in R if k in R[m]))

    panels = [("ke", "Kinetic energy [J]"), ("kept", "Kept displacement ratio"), ("step_ms", "ms / step"),
              ("truncated", "Truncated vertices / step")] + [(k, k) for k in extra]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4))
    for ax, (k, title) in zip(axs, panels):
        for m, M in R.items():
            y = np.array(M[k], float)
            if k == "angle":
                y = np.unwrap(y)
            ax.plot(M["t"][2:], y[2:], label=LABEL[m])
        ax.set_title(title); ax.set_xlabel("t [s]"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "compare.png"), dpi=120)
    plt.close(fig)
    md += ["", "![](compare.png)"]
    open(os.path.join(root, "summary.md"), "w").write("\n".join(md) + "\n")
    if not quiet:
        print("\n".join(md))


if __name__ == "__main__":
    import ui
    have = sorted(d for d in os.listdir("results") if os.path.isdir(os.path.join("results", d)))
    summarize(ui.choose("Scene:", [(d, d) for d in have]))
