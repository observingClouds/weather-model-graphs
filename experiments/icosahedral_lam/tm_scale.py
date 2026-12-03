import sys, numpy as np, torch, trimesh
from pathlib import Path
from scipy.spatial import cKDTree
ref = Path(sys.argv[1]); L = lambda n: torch.load(ref / f"{n}.pt", weights_only=False)
def xyz(ll):
    lon, lat = np.deg2rad(ll[:, 0].astype(np.float64)), np.deg2rad(ll[:, 1].astype(np.float64))
    return np.stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], 1)
mesh_x = xyz(L("mesh_lat_lon")[0].numpy()); ei = L("m2m_edge_index")[0].numpy()
nb = [set() for _ in mesh_x]
for u, v in ei.T: nb[u].add(v); nb[v].add(u)
faces = np.array(sorted({tuple(sorted((u, v, w))) for u in range(len(mesh_x)) for v in nb[u] if v > u for w in nb[u] & nb[v] if w > v}))
grid = L("grid_lat_lon").numpy(); nint = L("m2g_edge_index")[1].max() + 1
rng = np.random.default_rng(0); gx = xyz(grid[rng.choice(nint, 3000, replace=False)])
tri = mesh_x[faces]; cen = tri.mean(1); tree = cKDTree(cen)
def contains(p, f):
    a, b, c = mesh_x[f]; n = np.cross(b-a, c-a); q = p*(a@n)/(p@n)
    return all(np.cross(y-x, q-x)@n >= -1e-18 for x, y in [(a, b), (b, c), (c, a)])
true_f = np.array([next((fi for fi in tree.query(p, k=10)[1] if contains(p, faces[fi])), -1) for p in gx])
ok = true_f >= 0; gx, true_f = gx[ok], true_f[ok]
tm = trimesh.Trimesh(vertices=mesh_x, faces=faces, process=False)
cand = trimesh.proximity.nearby_faces(tm, gx)
in_cand = np.array([t in c for t, c in zip(true_f, cand)])
print("tol.zero =", trimesh.tol.zero, " median edge h =", np.median(np.linalg.norm(mesh_x[ei[0]] - mesh_x[ei[1]], axis=1)))
a, b, c = (tri[true_f][:, k] for k in range(3)); ab, ac = b - a, c - a
d = lambda u, v: np.einsum("ij,ij->i", u, v)
d1, d2, d3, d4 = d(ab, gx - a), d(ac, gx - a), d(ab, gx - b), d(ac, gx - b)
vc = d1 * d4 - d3 * d2
print(f"containing face: |vc| median {np.median(np.abs(vc)):.1e}  (vc < tol.zero for {100*np.mean(vc < trimesh.tol.zero):.0f}% -> 'edge AB' branch)")
for scale in [1.0, 6371.0, 6.371e6]:
    tm = trimesh.Trimesh(vertices=mesh_x * scale, faces=faces, process=False)
    _, dist, fid = trimesh.proximity.closest_point(tm, gx * scale)
    print(f"coordinates x {scale:>9g}: closest_point returns the containing face for {100*np.mean(fid == true_f):.1f}%")
