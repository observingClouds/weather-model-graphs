"""Find the rotation that maps trimesh's icosphere onto GraphCast's icosahedron."""
import itertools
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def kabsch(P, Q):
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    return Vt.T @ D @ U.T  # R such that R @ p ≈ q


def find_base_rotation(gc_vertices, gc_faces, tol=1e-6):
    tm = trimesh.creation.icosphere(subdivisions=0)
    tv = tm.vertices
    tree = cKDTree(gc_vertices)
    g_tri = gc_vertices[gc_faces[0]]
    for face in tm.faces:
        for perm in itertools.permutations(face):
            R = kabsch(tv[list(perm)], g_tri)
            if np.linalg.det(R) < 0:
                continue
            d, _ = tree.query(tv @ R.T)
            if d.max() < tol:
                return R
    raise RuntimeError("no rotation found")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    import nl_icosahedral_mesh as gc
    R = find_base_rotation(gc.get_icosahedron().vertices, gc.get_icosahedron().faces)
    print(np.round(R, 6))
    for lvl in range(6):
        gcm = gc.get_hierarchy_of_triangular_meshes_for_sphere(lvl)[-1]
        tm = trimesh.creation.icosphere(subdivisions=lvl)
        d, idx = cKDTree(gcm.vertices).query(tm.vertices @ R.T)
        # faces: map trimesh faces into gc indices and compare as sets
        tf = {tuple(sorted(f)) for f in idx[tm.faces]}
        gf = {tuple(sorted(f)) for f in gcm.faces}
        print(f"level {lvl}: max vertex dist {d.max():.1e}, bijective {len(set(idx)) == len(idx)}, faces equal {tf == gf}")
