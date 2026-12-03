"""Which triangle do neural-lam (trimesh closest point) and PR #76 (find_containing_triangle) pick, vs exact containment?"""
import sys
import numpy as np, torch
from pathlib import Path
from scipy.spatial import cKDTree
from weather_model_graphs.create.mesh.layouts.icosahedral import lat_lon_to_cartesian, find_containing_triangle

ref = Path(sys.argv[1])
L = lambda n: torch.load(ref / f"{n}.pt", weights_only=False)
xyz = lambda ll: lat_lon_to_cartesian(ll[:, 1].astype(np.float64), ll[:, 0].astype(np.float64))
grid = L("grid_lat_lon").numpy(); m2g = L("m2g_edge_index").numpy()
mesh_x = xyz(L("mesh_lat_lon")[0].numpy())
ei = L("m2m_edge_index")[0].numpy()
# faces of the reference finest mesh: triangles in the (undirected) edge graph
nbrs = [set() for _ in range(len(mesh_x))]
for u, v in ei.T: nbrs[u].add(v); nbrs[v].add(u)
faces = np.array(sorted({tuple(sorted((u, v, w))) for u in range(len(mesh_x)) for v in nbrs[u] if v > u for w in nbrs[u] & nbrs[v] if w > v}))

def exact_bary(p, tri):
    a, b, c = mesh_x[tri]
    n = np.cross(b - a, c - a)
    q = p * (a @ n) / (p @ n)  # radial projection of p onto the triangle's plane
    area = lambda x, y, z: np.cross(y - x, z - x) @ n
    tot = area(a, b, c)
    return np.array([area(q, b, c), area(a, q, c), area(a, b, q)]) / tot

rng = np.random.default_rng(0)
num_interior = m2g[1].max() + 1
sample = rng.choice(num_interior, 20000, replace=False)
ref_tri = {}
for m, g in m2g.T:
    ref_tri.setdefault(g, []).append(m)
gx = xyz(grid[sample])
centroids = mesh_x[faces].mean(axis=1); tree = cKDTree(centroids)
stats = dict(ref_exact=0, wmg_exact=0, same=0, wmg_none=0, n=0)
worst_ref, worst_wmg = [], []
for p, g in zip(gx, sample):
    rt = sorted(ref_tri[g]); br = exact_bary(p, rt)
    fi, w = find_containing_triangle(p, mesh_x, faces, centroids, tree, k_candidates=10)
    stats["n"] += 1
    stats["ref_exact"] += br.min() >= -1e-9
    worst_ref.append(br.min())
    if fi is None:
        stats["wmg_none"] += 1; continue
    wt = sorted(faces[fi]); bw = exact_bary(p, wt)
    stats["wmg_exact"] += bw.min() >= -1e-9
    worst_wmg.append(bw.min())
    stats["same"] += wt == rt
print({k: int(v) for k, v in stats.items()})
print("min exact barycentric weight in chosen triangle: ref %.3f, wmg %.3f" % (min(worst_ref), min(worst_wmg)))
print("wmg picks outside triangle (weight < 0): %.1f%% of points" % (100 * np.mean(np.array(worst_wmg) < -1e-9)))

# --- sanity checks on the reference triangles
face_set = {tuple(f) for f in faces}
is_face = np.mean([tuple(sorted(ref_tri[g])) in face_set for g in sample])
edge = np.median(np.linalg.norm(mesh_x[ei[0]] - mesh_x[ei[1]], axis=1))
d_ref = np.array([np.linalg.norm(mesh_x[sorted(ref_tri[g])].mean(0) - p) for p, g in zip(gx, sample)]) / edge
d_best = tree.query(gx)[0] / edge
print(f"reference triples that are mesh faces: {100 * is_face:.1f}%")
print(f"distance point -> centroid of reference triangle, in edges: median {np.median(d_ref):.2f}, max {d_ref.max():.2f}")
print(f"distance point -> nearest face centroid, in edges:            median {np.median(d_best):.2f}, max {d_best.max():.2f}")

# --- does trimesh's closest_point (neural-lam's m2g) reproduce the reference choice?
import trimesh
tm = trimesh.Trimesh(vertices=mesh_x, faces=faces, process=False)
_, dist, fidx = trimesh.proximity.closest_point(tm, gx)
tm_tri = [tuple(sorted(faces[i])) for i in fidx]
same_as_ref = np.mean([t == tuple(sorted(ref_tri[g])) for t, g in zip(tm_tri, sample)])
exact_ok = np.mean([exact_bary(p, list(t)).min() >= -1e-9 for p, t in zip(gx, tm_tri)])
print(f"trimesh {trimesh.__version__} closest_point: same triangle as reference {100 * same_as_ref:.1f}%, contains the point {100 * exact_ok:.1f}%")
# closest point on the correct (containing) triangle vs on the chosen one
print("distances returned by closest_point: median %.1e, max %.1e (sagitta of an edge ~ %.1e)" % (np.median(dist), dist.max(), edge**2 / 8))

# --- true distance from each point to its exactly-containing triangle
true_d = []
for p in gx[:2000]:
    for fi in tree.query(p, k=10)[1]:
        b = exact_bary(p, faces[fi])
        if b.min() >= -1e-9:
            a, bb, c = mesh_x[faces[fi]]
            n = np.cross(bb - a, c - a); n /= np.linalg.norm(n)
            true_d.append(abs((p - a) @ n)); break
print("distance to the containing triangle (exact): median %.1e, max %.1e, found for %d/2000" % (np.median(true_d), np.max(true_d), len(true_d)))
