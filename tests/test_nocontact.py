"""No contact: does a cloth pinned at two corners sag / does a tet cube fall to the ground and come to rest."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, warp as wp
from simplecontact import mesh as M
from simplecontact.config import make_params
from simplecontact.vbd import Sim
from simplecontact.metrics import penetrations

wp.config.quiet = True
for method in ("ogc", "dat", "ipc"):
    cl = M.cloth_grid(21, 21, 1.0, 1.0, origin=(0, 1, 0))
    P, _ = make_params(method)
    s = Sim(cl, P, pinned=[0, 20 * 21])
    for _ in range(240):
        s.step()
    x = s.x.numpy()
    print(f"[cloth {method}] colors={s.info['n_colors']} min y={x[:,1].min():.3f} "
          f"max edge stretch={np.max(np.linalg.norm(x[1:21]-x[:20],axis=1))/0.05:.3f} pen={penetrations(s)} "
          f"ms/step={1e3*np.mean(s.log['step_time'][10:]):.2f}")
    cube = M.tet_box(5, 5, 5, (0.2, 0.2, 0.2), origin=(0, 0.3, 0))
    P, _ = make_params(method, ground=0.0)
    s = Sim(cube, P)
    for _ in range(240):
        s.step()
    x = s.x.numpy()
    print(f"[cube  {method}] min y={x[:,1].min():.4f} height={np.ptp(x[:,1]):.4f} |v|max={np.abs(s.v.numpy()).max():.3f} "
          f"kept={np.mean(s.log['kept_ratio']):.3f}")
