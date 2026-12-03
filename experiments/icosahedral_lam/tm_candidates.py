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
_, d, fid = trimesh.proximity.closest_point(tm, gx)
print(f"points with a containing face: {len(gx)}")
print(f"containing face among nearby_faces candidates: {100*in_cand.mean():.1f}%   (closest_point correct: {100*np.mean(fid == true_f):.1f}%)")
print(f"candidates per point: median {np.median([len(c) for c in cand]):.0f}")
# is it the rtree? compare with exact AABB test
lo, hi = tri.min(1), tri.max(1)
dv = cKDTree(mesh_x).query(gx)[0][:, None] + trimesh.tol.merge
blo, bhi = gx - dv, gx + dv
exact = np.all((lo[true_f] <= bhi) & (hi[true_f] >= blo), axis=1)
print(f"containing face's AABB intersects the query box (exact numpy test): {100*exact.mean():.1f}%")
tb = tm.triangles_tree.bounds
print("rtree bounds:", tb, " numpy mesh bounds:", tm.bounds.ravel())
i = np.flatnonzero(~in_cand)[0]; f = true_f[i]
print("example miss: face AABB", lo[f], hi[f], "\n              query box", blo[i], bhi[i])
print("rtree hits for face's own AABB:", f in list(tm.triangles_tree.intersection(np.concatenate([lo[f], hi[f]]))))
