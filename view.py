"""Play back recorded vertex trajectories: one panel per method, side by side, cameras linked.

  python view.py           # menu: pick a scene that has results, then a mode
  python view.py --record  # side-by-side panels rendered off-screen to results/<scene>/compare.mp4
Modes:
  side by side : one panel per method (Planar-DAT / OGC / IPC (VBD) = mini-IPC), cameras linked
  single       : one window, buttons on the left choose which method is shown
Each method is a separate simulation (same initial state and forcing).
Controls: time slider, Play checkbox (or the space key).
"""
import argparse, json, os
import numpy as np
import pyvista as pv
import ui

ORDER = ["dat", "ogc", "ipc"]                      # panel order, left to right
LABEL = {"ogc": "OGC", "dat": "Planar-DAT", "ipc": "IPC (VBD)"}
COLOR = {"ogc": (0.95, 0.55, 0.2), "dat": (0.25, 0.6, 0.95), "ipc": (0.55, 0.8, 0.35)}


def load(root, m):
    """Recorded frames of one method (memory-mapped: only the frames shown are read from disk)."""
    d = os.path.join(root, m)
    x = np.load(os.path.join(d, "x.npy"), mmap_mode="r")
    meta = np.load(os.path.join(d, "meta.npz"))
    n = len(x)
    mp = os.path.join(d, "metrics.json")
    if os.path.exists(mp):                              # a run still in progress has only written part of x.npy
        n = min(n, json.load(open(mp)).get("frames_done", n))
    return dict(x=x, n=n, tris=meta["tris"], dt=float(meta["dt_frame"]), ground=float(meta["ground"]),
                sphere_c=meta["sphere_c"], sphere_r=float(meta["sphere_r"]))


def pick_scene():
    have = [d for d in sorted(os.listdir("results"))
            if any(os.path.exists(os.path.join("results", d, m, "x.npy")) for m in ORDER)]
    if not have:
        raise SystemExit("no results yet: run `python run.py` first")
    return ui.choose("Scene:", [(d, d) for d in have])


def view_hints(scene):
    """Optional `VIEW = dict(zoom=..., look_at=(x, y, z))` constant in scenes/<scene>.py (camera only)."""
    p = os.path.join("scenes", scene + ".py")
    return getattr(ui.load_module(p), "VIEW", {}) if os.path.exists(p) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="render to results/<scene>/compare.mp4 instead of opening a window")
    a = ap.parse_args()
    scene = pick_scene()
    single = not a.record and ui.choose("Mode:", [("side", "side by side (one panel per method)"),
                                                  ("single", "single window, choose the method with buttons")],
                                        default="side") == "single"
    root = os.path.join("results", scene)
    methods = [m for m in ORDER if os.path.exists(os.path.join(root, m, "x.npy"))]
    D = {m: load(root, m) for m in methods}
    t_end = min((D[m]["n"] - 1) * D[m]["dt"] for m in methods)
    dt_play = D[methods[0]]["dt"]

    n_panels = 1 if single else len(methods)
    pl = pv.Plotter(shape=(1, n_panels), window_size=(900, 720) if single else (600 * n_panels, 620), border=True,
                    off_screen=a.record)
    meshes, actors = {}, {}
    x0 = D[methods[0]]["x"][0]
    lo, hi = x0.min(0), x0.max(0)
    size = float(np.linalg.norm(hi - lo))
    for k, m in enumerate(methods):
        d = D[m]
        if not single or k == 0:                       # colliders: once per panel
            pl.subplot(0, 0 if single else k)
            if not np.isnan(d["ground"]):
                c = (lo + hi) / 2
                pl.add_mesh(pv.Plane(center=(c[0], d["ground"], c[2]), direction=(0, 1, 0), i_size=2 * size,
                                     j_size=2 * size), color=(0.85, 0.85, 0.85), opacity=0.6)
            if d["sphere_r"] > 0:
                pl.add_mesh(pv.Sphere(radius=d["sphere_r"] * 0.995, center=d["sphere_c"]), color=(0.6, 0.6, 0.6))
        faces = np.hstack([np.full((len(d["tris"]), 1), 3), d["tris"]]).astype(np.int64).ravel()
        meshes[m] = pv.PolyData(np.array(d["x"][0], np.float32), faces)
        actors[m] = pl.add_mesh(meshes[m], color=COLOR[m], smooth_shading=False, show_edges=len(d["tris"]) < 5000,
                                edge_color=(0.2, 0.2, 0.2), line_width=0.5)
        if not single:
            pl.add_text(LABEL[m], font_size=12)
    if not single:
        pl.link_views()                                # one shared camera for every panel
    hint = view_hints(scene)
    c = np.array(hint.get("look_at", (lo + hi) / 2), float)
    pl.camera_position = [tuple(c + size * np.array([0.5, 0.6, 1.3])), tuple(c), (0, 1, 0)]
    pl.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))   # keep that direction, fit the first frame (not the ground)
    pl.camera.focal_point = tuple(c)
    pl.camera.zoom(hint.get("zoom", 1.0))

    state = dict(t=0.0, play=False, sel=methods[0])

    def show(t):
        state["t"] = t
        for m in ([state["sel"]] if single else methods):   # same simulated time in every panel
            d = D[m]
            i = min(int(round(t / d["dt"])), d["n"] - 1)
            meshes[m].points = np.array(d["x"][i], np.float32)
        pl.camera.clipping_range = (1e-3 * size, 1e3 * size)   # linked panels share one camera: fixed wide range, so no
                                                               # panel's geometry is clipped by another panel's bounds

    if a.record:
        record(pl, show, t_end, dt_play, os.path.join(root, "compare.mp4"))
        return
    pl.subplot(0, 0)
    if single:
        add_method_buttons(pl, methods, actors, state, lambda: show(state["t"]))
    slider = pl.add_slider_widget(show, rng=[0.0, t_end], value=0.0, title="t [s]", fmt="%.2f",
                                  pointa=(0.25, 0.06), pointb=(0.95, 0.06), style="modern")

    def set_play(v):
        state["play"] = bool(v)

    button = pl.add_checkbox_button_widget(set_play, value=False, position=(10, 10), size=30)
    pl.add_text("Play", position=(48, 14), font_size=10)

    def toggle():
        state["play"] = not state["play"]
        button.GetRepresentation().SetState(int(state["play"]))

    pl.add_key_event("space", toggle)

    def tick(_step):
        if state["play"]:
            t = state["t"] + dt_play
            t = 0.0 if t > t_end else t
            slider.GetRepresentation().SetValue(t)
            show(t)
            pl.render()

    pl.add_timer_event(max_steps=10 ** 9, duration=int(1000 * dt_play), callback=tick)
    pl.show()


def add_method_buttons(pl, methods, actors, state, refresh):
    """Single-window mode: radio-style buttons (one per method) that choose the visible mesh."""
    title = pl.add_text(LABEL[state["sel"]], position="upper_left", font_size=12)
    buttons = {}

    def select(m):
        state["sel"] = m
        for k in methods:
            actors[k].SetVisibility(k == m)
            buttons[k].GetRepresentation().SetState(int(k == m))
        title.SetText(2, LABEL[m])                      # 2 = upper-left corner
        refresh()

    for j, m in enumerate(methods):
        y = 120 + 45 * (len(methods) - 1 - j)
        buttons[m] = pl.add_checkbox_button_widget(lambda v, m=m: select(m), value=(j == 0), position=(10, y), size=30,
                                                   color_on=COLOR[m])
        pl.add_text(LABEL[m], position=(48, y + 4), font_size=10)
    select(state["sel"])


def record(pl, show, t_end, dt, path):
    """Write every recorded frame (same simulated time in all panels) to an mp4 at real-time speed."""
    pl.subplot(0, 0)
    label = pl.add_text("t = 0.00 s", position="lower_left", font_size=10)
    pl.open_movie(path, framerate=round(1.0 / dt), quality=8)
    n = int(round(t_end / dt)) + 1
    for i in range(n):
        show(i * dt)
        label.SetText(0, f"t = {i * dt:.2f} s")
        pl.write_frame()
    pl.close()
    print(f"wrote {path} ({n} frames)")


if __name__ == "__main__":
    main()
