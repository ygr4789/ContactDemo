"""Run a scene with OGC / Planar-DAT / mini-IPC, each in its own simulation (same initial state and forcing).

  python run.py                                   # menu: pick a scene, then methods (default: all three)
  python run.py scenes/cloth_twist_1.py             # all three methods, no menu
  python run.py scenes/cloth_twist_1.py --method dat [--frames 200]
  python run.py scenes/cloth_layers.py --method dat --device cpu --start-from ogc:120 --frames 2
      # benchmark: restart from frame 120 of the recorded OGC run, run 2 frames on the CPU (single thread)

Output per method (streamed to disk while running, so long runs can be viewed while in progress):
  results/<scene>/<method>/x.npy         (frames+1, N, 3) float32 vertex positions (memory-mapped)
  results/<scene>/<method>/meta.npz      surface triangles, frame dt, colliders (for view.py)
  results/<scene>/<method>/metrics.json  per-frame metrics; 'frames_done' = number of frames written
After all methods: results/<scene>/summary.md + compare.png (compare.summarize).
Benchmark runs (--start-from) only write results/<scene>/bench/<device>_<method>.json (timings + metrics, no frames).
"""
import argparse, json, os, time
import numpy as np
import warp as wp
from simplecontact.config import make_params
from simplecontact.vbd import Sim
from simplecontact import metrics as MT
import ui

METHODS = ["ogc", "dat", "ipc"]


def load_scene(path):
    return ui.load_module(path).build()


def save_json(path, M):
    with open(path + ".tmp", "w") as fp:
        json.dump(M, fp)
    os.replace(path + ".tmp", path)


def restart_state(out_root, name, src, frame):
    """Position and velocity at a recorded frame of another run (velocity from the two last recorded frames)."""
    d = os.path.join(out_root, name, src)
    X = np.load(os.path.join(d, "x.npy"), mmap_mode="r")
    dt_frame = float(np.load(os.path.join(d, "meta.npz"))["dt_frame"])
    x1, x0 = np.array(X[frame]), np.array(X[frame - 1])
    return x1, (x1 - x0) / dt_frame, frame * dt_frame


def run(scene_path, method, frames=None, out_root="results", quiet=False, device="cuda:0", start_from=None):
    """start_from = (source method, frame): benchmark mode, restart from that recorded state, write only bench/*.json."""
    wp.config.quiet = True
    sc = load_scene(scene_path)
    name = os.path.splitext(os.path.basename(scene_path))[0]
    P, cfg = make_params(method, **sc.get("params", {}))
    pinned = np.asarray(sc.get("pinned", []), int)
    t0 = time.perf_counter()
    sim = Sim(sc["mesh"], P, pinned=pinned, iterations=sc.get("iterations", 10), device=device)
    setup_s = time.perf_counter() - t0
    frames = frames or sc["frames"]
    sub = sc.get("substeps", 4)
    check_every = sc.get("check_every", 1)          # penetration check is expensive on huge scenes
    pin_fn, release, track = sc.get("pin_fn"), sc.get("release"), sc.get("track")
    keep = np.ones(len(pinned), bool)
    released = False
    bench = start_from is not None
    if bench:
        x, v, sim.t = restart_state(out_root, name, *start_from)
        sim.x.assign(x); sim.v.assign(v)
        check_every = frames                         # only check penetrations on the last frame

    if bench:
        out = os.path.join(out_root, name, "bench")
        os.makedirs(out, exist_ok=True)
        mpath = os.path.join(out, f"{'cpu' if device == 'cpu' else 'gpu'}_{method}.json")
        X = None
    else:
        out = os.path.join(out_root, name, method)
        os.makedirs(out, exist_ok=True)
        sphere = cfg["sphere"] or ((0.0, 0.0, 0.0), 0.0)
        np.savez(os.path.join(out, "meta.npz"), tris=sim.info["s_tris"], dt_frame=P.dt * sub,
                 ground=np.nan if cfg["ground"] is None else cfg["ground"],
                 sphere_c=np.array(sphere[0], float), sphere_r=float(sphere[1]))
        X = np.lib.format.open_memmap(os.path.join(out, "x.npy"), mode="w+", dtype=np.float32, shape=(frames + 1, sim.n, 3))
        X[0] = sim.x.numpy()
        mpath = os.path.join(out, "metrics.json")
    M = dict(t=[], ke=[], pen=[], dmin=[], step_ms=[], detect_ms=[], n_detect=[], kept=[], truncated=[],
             frames_done=1, setup_s=setup_s, n_verts=sim.n, device=device, start_from=start_from)
    if not quiet:
        print(f"[{name}/{method}] verts={sim.n} surf_tris={sim.info['n_stri']} colors={sim.info['n_colors']}  "
              f"r={P.r:.4g} k={P.k_c:.4g} r_q={P.r_q:.4g} gamma={P.gamma}  (setup {setup_s:.1f}s)")
    wall = time.perf_counter()
    for f in range(frames):
        lo = len(sim.log["step_time"])
        for _ in range(sub):
            t1 = sim.t + P.dt
            if release is not None and not released and t1 > release[1]:
                sim.unpin(release[0])
                keep, released = np.isin(pinned, release[0], invert=True), True
            pos = pin_fn(t1)[keep] if pin_fn is not None and keep.any() else None
            sim.step(pos)
        lg = sim.log
        M["t"].append(sim.t)
        M["ke"].append(MT.kinetic_energy(sim))
        M["pen"].append(MT.penetrations(sim) if (f % check_every == 0 or f == frames - 1) else -1)   # -1 = not checked
        M["dmin"].append(MT.min_distance(sim))
        M["step_ms"].append(1e3 * float(np.mean(lg["step_time"][lo:])))
        M["detect_ms"].append(1e3 * float(np.mean(lg["detect_time"][lo:])))
        M["n_detect"].append(float(np.mean(lg["n_detect"][lo:])))
        M["kept"].append(float(np.mean(lg["kept_ratio"][lo:])))
        M["truncated"].append(float(np.mean(lg["truncated"][lo:])))
        x = sim.x.numpy()
        if track is not None:
            for k, v in track(x, sim.t).items():
                M.setdefault(k, []).append(v)
        M["frames_done"] = f + 2
        M["wall_s"] = time.perf_counter() - wall
        if X is not None:
            X[f + 1] = x
        if f % 10 == 9 or f == frames - 1:
            if X is not None:
                X.flush()
            save_json(mpath, M)
        if not quiet and (f % 20 == 0 or f == frames - 1):
            pen = M["pen"][-1]
            print(f"  frame {f:4d} t={sim.t:.2f}  pen={'-' if pen < 0 else pen}  dmin={M['dmin'][-1]:.2e}  "
                  f"kept={M['kept'][-1]:.3f}  {M['step_ms'][-1]:.1f} ms/step", flush=True)
    del X
    if not quiet:
        print(f"  done: {M['wall_s']:.1f}s  total penetrations={sum(p for p in M['pen'] if p > 0)}  -> {out}")
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", help="scene file; omit to pick from a menu")
    ap.add_argument("--method", choices=METHODS + ["all"], default=None)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu = Warp CPU backend (single thread)")
    ap.add_argument("--start-from", default=None, metavar="METHOD:FRAME",
                    help="benchmark mode: restart from a recorded frame of another run, write only bench/*.json")
    a = ap.parse_args()
    if a.scene is None:
        a.scene = ui.choose("Scene:", ui.scene_files())
        a.method = a.method or ui.choose("Methods:", [("all", "all three (OGC, Planar-DAT, mini-IPC)")] +
                                         [(m, m) for m in METHODS], default="all")
    methods = METHODS if (a.method or "all") == "all" else [a.method]
    device = "cuda:0" if a.device == "cuda" else "cpu"
    start = None
    if a.start_from:
        src, frame = a.start_from.split(":")
        start = (src, int(frame))
    for m in methods:
        run(a.scene, m, a.frames, device=device, start_from=start)
    if start is None:
        from compare import summarize
        summarize(os.path.splitext(os.path.basename(a.scene))[0], quiet=True)


if __name__ == "__main__":
    main()
