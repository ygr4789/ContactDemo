# ContactDemo — OGC · Planar-DAT · IPC

A small learning re-implementation of OGC (SIGGRAPH 2025) and Planar-DAT (SIGGRAPH 2026) cloth contact, with a mini-IPC
baseline, in Python + NVIDIA Warp. All three share one VBD solver; only the contact energy and the displacement filter differ.

## Install

```bash
micromamba env create -f environment.yml   # once
micromamba activate contactdemo
```

## Run

```bash
python run.py            # pick a scene and methods -> results/<scene>/summary.md, compare.png
python view.py           # playback: side by side (one panel per method) or one window with method buttons
python view.py --record  # write results/<scene>/compare.mp4
python compare.py        # rebuild summary/plots from existing results
```

## Scenes

- `envelope_drop` — sewn two-sheet envelope falls next to a single sheet
- `cloth_twist_1` — strip twisted 8 turns, then released (OGC Fig.12)
- `cloth_twist_2` — square cloth twisted with a large contact radius (OGC Fig.2)
- `cloth_layers` — 50 sheets dropped on a sphere (OGC Fig.10)
- `dat_cloth_unroll` — rolled strip unrolls on a prism (DAT Fig.11)
- `dat_gift_drop` — tet blocks tied with cloth straps fall (DAT Fig.12)
- `dat_oscillating_layers` — three stacked sheets, one edge driven (DAT Fig.15)

## Docs (Korean)

- [docs/usage.md](docs/usage.md) — running details, options, viewer controls, folder layout
- [docs/results.md](docs/results.md) — scene table, all results and caveats
- [docs/code_tour.md](docs/code_tour.md) — code reading order
- [docs/analysis.md](docs/analysis.md) — original source (Newton / Gaia / IPC) vs. papers
- [docs/notes_newton_raw.md](docs/notes_newton_raw.md), [docs/notes_gaia_ipc_raw.md](docs/notes_gaia_ipc_raw.md) — raw working notes
