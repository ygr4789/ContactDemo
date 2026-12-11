"""Mesh generation and topology preparation — all computed once on the CPU (numpy).

What is built here
  - cloth: square-grid triangle mesh
  - volume: tet mesh of a box split into 5 tets per cell
  - common: surface triangles/edges, vertex adjacency lists (CSR), bending stencils, graph coloring
Multiple objects are combined into a single mesh with `Mesh.merge` (the contact code does not distinguish objects).
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Mesh:
    x: np.ndarray                                   # (N,3) vertex positions
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))   # cloth triangles (membrane energy)
    tets: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int32))   # volumetric tetrahedra
    density: np.ndarray = None                      # (N,) per-object density used to compute per-vertex mass
    mass: np.ndarray = None                         # (N,) lumped mass
    seam: np.ndarray = None                         # (N,) bool, optional: bending hinges with both ends on a seam are dropped

    @staticmethod
    def merge(meshes):
        xs, tris, tets, ms, seams, off = [], [], [], [], [], 0
        for m in meshes:
            xs.append(m.x); tris.append(m.tris + off); tets.append(m.tets + off); ms.append(m.mass)
            seams.append(m.seam if m.seam is not None else np.zeros(len(m.x), bool))
            off += len(m.x)
        return Mesh(np.concatenate(xs).astype(np.float32),
                    np.concatenate(tris).astype(np.int32).reshape(-1, 3),
                    np.concatenate(tets).astype(np.int32).reshape(-1, 4),
                    mass=np.concatenate(ms).astype(np.float32), seam=np.concatenate(seams))


# ----------------------------------------------------------------------------- generators
def cloth_grid(nx, ny, size_x, size_y, origin=(0, 0, 0), plane="xz", areal_density=0.2):
    """Cloth as an nx*ny vertex grid. plane='xz' is horizontal, 'xy' is vertical."""
    u, v = np.meshgrid(np.linspace(0, size_x, nx), np.linspace(0, size_y, ny), indexing="ij")
    if plane == "xz":
        x = np.stack([u, np.zeros_like(u), v], -1)
    else:
        x = np.stack([u, v, np.zeros_like(u)], -1)
    x = x.reshape(-1, 3) + np.asarray(origin, np.float32)
    idx = lambda i, j: i * ny + j
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            # alternate the diagonal direction to reduce anisotropy
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    tris = np.array(tris, np.int32)
    m = Mesh(x.astype(np.float32), tris=tris)
    m.mass = _lumped_mass_tri(m.x, tris, areal_density)
    return m


def cloth_envelope(nx, ny, size_x, size_y, gap, origin=(0, 0, 0), areal_density=0.2):
    """Two vertical (xy) sheets facing each other at z = ±gap/2, sewn along their whole border:
    the border vertices are shared and sit at z = 0 (like a flat envelope / pillow case)."""
    a = cloth_grid(nx, ny, size_x, size_y, origin=origin, plane="xy")
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    border = ((i == 0) | (i == nx - 1) | (j == 0) | (j == ny - 1)).ravel()
    inner = np.where(~border)[0]
    x_a = a.x.copy(); x_a[inner, 2] += gap / 2
    x_b = a.x[inner].copy(); x_b[:, 2] -= gap / 2
    remap = np.arange(len(a.x))                      # sheet B: border → sheet A's vertex, interior → new vertex
    remap[inner] = len(a.x) + np.arange(len(inner))
    tris_b = remap[a.tris][:, [0, 2, 1]]             # flipped winding (the second sheet faces the other way)
    x = np.concatenate([x_a, x_b]).astype(np.float32)
    tris = np.concatenate([a.tris, tris_b]).astype(np.int32)
    m = Mesh(x, tris=tris, seam=np.concatenate([border, np.zeros(len(inner), bool)]))
    m.mass = _lumped_mass_tri(m.x, tris, areal_density)
    return m


def cloth_spiral(n_s, n_w, length, width, r0, pitch, center=(0, 0, 0), end_angle=-np.pi / 2, areal_density=0.2):
    """A strip rolled up as an Archimedean spiral r = r0 + pitch·φ/2π around the z axis (DAT Fig. 11 roll).
    The strip winds clockwise going outward (seen from +z), so a roll that rolls toward +x unwinds; the outer end sits at
    `end_angle` (radians, measured from +x; default: the bottom). Grid: n_s vertices along the strip (arc length), n_w across (z)."""
    flat = cloth_grid(n_s, n_w, length, width, plane="xz")          # x = arc length, z = across
    phi = np.linspace(0.0, 1.0, 20001) * (4 * np.pi * length / pitch) ** 0.5 + 1e-9
    arc = r0 * phi + pitch * phi ** 2 / (4 * np.pi)                 # arc length of the spiral up to angle φ
    phi_s = np.interp(flat.x[:, 0], arc, phi)
    rad = r0 + pitch * phi_s / (2 * np.pi)
    ang = -phi_s + (phi_s.max() + end_angle)                        # clockwise outward, outer end at end_angle
    c = np.asarray(center, np.float32)
    x = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang), c[2] + flat.x[:, 2] - width / 2], -1)
    m = Mesh(x.astype(np.float32), tris=flat.tris)
    m.mass = _lumped_mass_tri(m.x, flat.tris, areal_density)
    return m


def tent(n_u, n_z, half_width, height, length, center=(0, 0, 0)):
    """Open triangular prism (two slanted faces meeting at a ridge along z), as a triangle mesh.
    Meant to be pinned: a static prism-shaped collider (DAT Fig. 11) without a new analytic collider type."""
    slant = float(np.hypot(half_width, height))
    flat = cloth_grid(n_u, n_z, 2 * slant, length, plane="xz")
    u = flat.x[:, 0]
    a = np.where(u < slant, u, 2 * slant - u) / slant              # 0 at the feet, 1 at the ridge
    c = np.asarray(center, np.float32)
    x = np.stack([c[0] + np.where(u < slant, -1.0, 1.0) * half_width * (1 - a), c[1] + height * a,
                  c[2] + flat.x[:, 2] - length / 2], -1)
    m = Mesh(x.astype(np.float32), tris=flat.tris)
    m.mass = np.ones(len(x), np.float32)                            # irrelevant (pinned)
    return m


def strap_loop(n_w, half_u, half_y, width, edge, center=(0, 0, 0), axis="x", areal_density=0.2):
    """Closed cloth strap around a box, like the ribbon of a gift (DAT Fig. 12 / Newton example_softbody_gift.py).
    The loop runs around a rectangle of half sizes (half_u, half_y) in the plane spanned by y and u (u = x if
    axis == 'x', else z); the strap width runs along the other horizontal axis. Corners are exact vertices."""
    nu, ny = max(int(round(2 * half_u / edge)), 1), max(int(round(2 * half_y / edge)), 1)
    path = []                                                       # (u, y) corners walked counter-clockwise
    for k in range(nu):
        path.append((-half_u + 2 * half_u * k / nu, -half_y))
    for k in range(ny):
        path.append((half_u, -half_y + 2 * half_y * k / ny))
    for k in range(nu):
        path.append((half_u - 2 * half_u * k / nu, half_y))
    for k in range(ny):
        path.append((-half_u, half_y - 2 * half_y * k / ny))
    n = len(path)
    w = np.linspace(-width / 2, width / 2, n_w)
    c = np.asarray(center, np.float32)
    x = []
    for (pu, py) in path:
        for pw in w:
            x.append((c[0] + pu, c[1] + py, c[2] + pw) if axis == "x" else (c[0] + pw, c[1] + py, c[2] + pu))
    idx = lambda i, j: (i % n) * n_w + j
    tris = []
    for i in range(n):
        for j in range(n_w - 1):
            tris += [(idx(i, j), idx(i + 1, j), idx(i, j + 1)), (idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1))]
    m = Mesh(np.array(x, np.float32), tris=np.array(tris, np.int32))
    m.mass = _lumped_mass_tri(m.x, m.tris, areal_density)
    return m


def tet_box(nx, ny, nz, size, origin=(0, 0, 0), density=1000.0):
    """Split a box into (nx-1)(ny-1)(nz-1) cells, each split into 5 tets."""
    sx, sy, sz = size
    g = np.stack(np.meshgrid(np.linspace(0, sx, nx), np.linspace(0, sy, ny),
                             np.linspace(0, sz, nz), indexing="ij"), -1).reshape(-1, 3)
    x = g + np.asarray(origin, np.float32)
    idx = lambda i, j, k: (i * ny + j) * nz + k
    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = [idx(i + a, j + b, k + cc) for a in (0, 1) for b in (0, 1) for cc in (0, 1)]
                # c[0..7] = (000,001,010,011,100,101,110,111); 5-tet split mirrored for even/odd cells
                if (i + j + k) % 2 == 0:
                    t = [(0, 4, 2, 1), (6, 2, 4, 7), (5, 1, 7, 4), (3, 7, 1, 2), (1, 2, 4, 7)]
                else:
                    t = [(4, 0, 5, 6), (2, 6, 3, 0), (1, 5, 0, 3), (7, 3, 6, 5), (0, 3, 5, 6)]
                tets += [tuple(c[q] for q in tt) for tt in t]
    tets = np.array(tets, np.int32)
    # orient every tet to have positive volume
    x0, x1, x2, x3 = (x[tets[:, q]] for q in range(4))
    vol = np.einsum("ij,ij->i", np.cross(x1 - x0, x2 - x0), x3 - x0)
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    m = Mesh(x.astype(np.float32), tets=tets)
    m.mass = _lumped_mass_tet(m.x, tets, density)
    return m


def _lumped_mass_tri(x, tris, rho):
    a = 0.5 * np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1)
    m = np.zeros(len(x), np.float32)
    for q in range(3):
        np.add.at(m, tris[:, q], rho * a / 3)
    return m


def _lumped_mass_tet(x, tets, rho):
    x0, x1, x2, x3 = (x[tets[:, q]] for q in range(4))
    v = np.abs(np.einsum("ij,ij->i", np.cross(x1 - x0, x2 - x0), x3 - x0)) / 6
    m = np.zeros(len(x), np.float32)
    for q in range(4):
        np.add.at(m, tets[:, q], rho * v / 4)
    return m


# ----------------------------------------------------------------------------- topology
def tet_surface(tets):
    """Boundary faces = faces belonging to exactly one tet. Oriented to face outward."""
    faces = {}
    for t in tets:
        for f, opp in (((t[1], t[2], t[3]), t[0]), ((t[0], t[3], t[2]), t[1]),
                       ((t[0], t[1], t[3]), t[2]), ((t[0], t[2], t[1]), t[3])):
            key = tuple(sorted(f))
            faces.setdefault(key, []).append(f)
    return np.array([v[0] for v in faces.values() if len(v) == 1], np.int32).reshape(-1, 3)


def edges_of(tris):
    """Unique edges (i<j) of the triangles, and the opposite vertices of the triangles attached to each edge (at most 2, -1 if none)."""
    emap = {}
    for t in tris:
        for a, b, c in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
            key = (min(a, b), max(a, b))
            emap.setdefault(key, []).append(c)
    edges = np.array(list(emap.keys()), np.int32).reshape(-1, 2)
    opp = np.full((len(edges), 2), -1, np.int32)
    for i, k in enumerate(emap.keys()):
        o = emap[k][:2]
        opp[i, :len(o)] = o
    return edges, opp


def csr(lists, n):
    """lists[i] = items attached to vertex i → (offsets, flat) CSR arrays."""
    off = np.zeros(n + 1, np.int32)
    off[1:] = np.cumsum([len(l) for l in lists])
    flat = np.array([e for l in lists for e in l], np.int32) if off[-1] > 0 else np.zeros(1, np.int32)
    return off, flat


def vertex_adjacency(n, elems):
    """Vertex → list of (element id * 4 + local index within that element)."""
    lists = [[] for _ in range(n)]
    for e, el in enumerate(elems):
        for q, v in enumerate(el):
            if v >= 0:
                lists[v].append(e * 4 + q)
    return csr(lists, n)


def greedy_coloring(n, stencils):
    """Vertices sharing an element (stencil) get different colors. For parallelizing VBD's Gauss–Seidel."""
    nbr = [set() for _ in range(n)]
    for st in stencils:
        st = [v for v in st if v >= 0]
        for a in st:
            nbr[a].update(st)
    color = -np.ones(n, np.int32)
    order = np.argsort([-len(s) for s in nbr])  # highest-degree vertices first
    for v in order:
        used = {color[u] for u in nbr[v] if u != v}
        c = 0
        while c in used:
            c += 1
        color[v] = c
    return [np.where(color == c)[0].astype(np.int32) for c in range(color.max() + 1)]
