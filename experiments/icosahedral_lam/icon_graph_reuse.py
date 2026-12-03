"""
Can the graph built for one level-7 domain be reused for another one?

All level-7 domains are 2x2 parallelograms of complete level-7 triangles with the
same orientation, so their ICON-coarsened graphs should be identical up to a
relabelling of the nodes. Every node gets a domain-independent key:

- mesh node: (level, i, j), its lattice coordinates in the parallelogram
  (units: R2B13 vertex spacing, origin at the western acute corner)
- grid node (ICON cell): the sorted lattice coordinates of its 3 vertices

Then the edge sets of every component are compared, and the edge features
(`len`, `vdiff`) of corresponding edges.

usage (from mllam-exps-ShCu):
    PYTHONPATH=<weather-model-graphs>/src uv run python icon_graph_reuse.py domain23 domain71
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from icon_mesh_level7 import build_domain_graph, lonlat_to_xyz  # noqa: E402

EARTH_KM = 6371.229


class Lattice:
    """Lattice coordinates (i, j) of the R2B13 vertices of a parallelogram domain."""

    def __init__(self, b):
        grid, cells, tree = b["grid"], b["cells"], b["tree"]
        self.voc = grid.vertex_of_cell.values[:, cells].T.astype(np.int64) - 1  # (ncell, 3)
        verts = np.unique(self.voc)
        vxyz = lonlat_to_xyz(tree.vlon[verts], tree.vlat[verts])
        c = vxyz.mean(0)
        self.c = c / np.linalg.norm(c)
        e1 = np.cross([0.0, 0.0, 1.0], self.c)
        self.e1 = e1 / np.linalg.norm(e1)  # east
        self.e2 = np.cross(self.c, self.e1)  # north
        p = self.project(vxyz)
        # corners from the topology: an acute (60 deg) corner is in 1 cell, an
        # obtuse (120 deg) corner in 2, other boundary vertices in 3
        ncell = np.bincount(np.searchsorted(verts, self.voc.ravel()), minlength=len(verts))
        acute, obtuse = np.flatnonzero(ncell == 1), np.flatnonzero(ncell == 2)
        assert len(acute) == 2 and len(obtuse) == 2, (len(acute), len(obtuse))
        k0 = min(acute, key=lambda k: p[k][0])  # western acute corner
        self.origin = p[k0]
        ends = [p[k] for k in obtuse]
        ends.sort(key=lambda q: np.arctan2(*(q - self.origin)[::-1]))  # axis 1: smaller polar angle
        n = 2 * 2 ** b["dom_level"]  # vertex intervals per side
        self.basis_inv = np.linalg.inv(np.stack([ends[0] - self.origin, ends[1] - self.origin], axis=1)) * n
        self.n = n
        # A global affine lattice does not fit: bisection on the sphere does not
        # give straight lattice lines in any projection (up to ~0.5 spacings off
        # here). Walk the cell edges from the corner instead; a single edge is
        # one lattice step, which the local geometry determines unambiguously.
        ij = self.lattice(vxyz)
        local = np.searchsorted(verts, self.voc)  # cells in local vertex indices
        nbrs = [[] for _ in verts]
        for a, b_ in ((0, 1), (1, 2), (2, 0)):
            for u, v in zip(local[:, a], local[:, b_]):
                nbrs[u].append(v)
                nbrs[v].append(u)
        key = np.full((len(verts), 2), np.iinfo(np.int64).min, dtype=np.int64)
        key[k0] = 0
        queue, head = [k0], 0
        steps = {(1, 0), (0, 1), (-1, 0), (0, -1), (1, -1), (-1, 1)}
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in nbrs[u]:
                step = tuple(np.round(ij[v] - ij[u]).astype(int))
                assert step in steps, step
                if key[v, 0] == np.iinfo(np.int64).min:
                    key[v] = key[u] + step
                    queue.append(v)
                else:
                    assert tuple(key[v] - key[u]) == step
        assert head == len(verts)
        assert key.min() == 0 and key.max() == n
        self.residual = float(np.abs(ij - key).max())  # distortion vs. an affine lattice
        self.vertex_key = dict(zip(verts.tolist(), map(tuple, key.tolist())))
        assert len(set(self.vertex_key.values())) == len(verts)
        self.vertex_tree = cKDTree(vxyz)
        self.verts = verts

    def project(self, xyz):
        return np.stack([xyz @ self.e1, xyz @ self.e2], axis=1) / (xyz @ self.c)[:, None]

    def lattice(self, xyz):
        return (self.project(xyz) - self.origin) @ self.basis_inv.T


def node_keys(b, lat):
    """Domain-independent key for every node of every component."""
    cells_tree = cKDTree(lonlat_to_xyz(b["clon"], b["clat"]))
    keys = {}
    for name, g in b["comps"].items():
        k = {}
        nodes = list(g.nodes)
        pos = np.array([g.nodes[n]["pos"] for n in nodes])
        xyz = lonlat_to_xyz(pos[:, 0], pos[:, 1])
        is_grid = np.array([g.nodes[n]["type"] == "grid" for n in nodes])
        if is_grid.any():
            d, ci = cells_tree.query(xyz[is_grid])
            assert d.max() < 1e-9
            for n, c in zip(np.array(nodes, dtype=object)[is_grid], ci):
                k[n] = ("g",) + tuple(sorted(lat.vertex_key[v] for v in lat.voc[c]))
        if (~is_grid).any():
            # mesh nodes are ICON vertices
            d, vi = lat.vertex_tree.query(xyz[~is_grid])
            assert d.max() < 1e-9
            for n, v in zip(np.array(nodes, dtype=object)[~is_grid], vi):
                k[n] = ("m", g.nodes[n]["level"]) + lat.vertex_key[int(lat.verts[v])]
        assert len(set(k.values())) == len(k), name
        keys[name] = k
    return keys


def canonical_edges(b, keys):
    out = {}
    for name, g in b["comps"].items():
        k = keys[name]
        out[name] = {(k[u], k[v], str(d.get("level", ""))): d for u, v, d in g.edges(data=True)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain_a", nargs="?", default="domain23")
    ap.add_argument("domain_b", nargs="?", default="domain71")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 3, 2, 1])
    args = ap.parse_args()

    res = {}
    for dom in (args.domain_a, args.domain_b):
        b = build_domain_graph(dom, args.levels)
        lat = Lattice(b)
        print(f"{dom}: lattice {lat.n}x{lat.n} intervals, max deviation from an affine "
              f"lattice {lat.residual:.2f} vertex spacings")
        res[dom] = (b, canonical_edges(b, node_keys(b, lat)))

    (ba, ea), (bb, eb) = res[args.domain_a], res[args.domain_b]
    print(f"\n{args.domain_a}: centre {ba['clat'].mean():.2f}N {ba['clon'].mean():.2f}E | "
          f"{args.domain_b}: centre {bb['clat'].mean():.2f}N {bb['clon'].mean():.2f}E")
    print(f"{'component':>10} | {'edges A':>8} | {'edges B':>8} | {'only A':>6} | {'only B':>6} | "
          f"len rel. diff (median / max) | vdiff angle diff, deg (median / max)")
    for name in ea:
        A, B = ea[name], eb[name]
        common = A.keys() & B.keys()
        la = np.array([A[e]["len"] for e in common])
        lb = np.array([B[e]["len"] for e in common])
        rel = np.abs(lb - la) / np.maximum(la, 1e-15)
        nz = la > 1e-12  # zero-length up/down edges between coinciding nodes
        va = np.array([A[e]["vdiff"] for e in common])[nz]
        vb = np.array([B[e]["vdiff"] for e in common])[nz]
        ang = np.degrees(np.abs(np.arctan2(va[:, 1], va[:, 0]) - np.arctan2(vb[:, 1], vb[:, 0])))
        ang = np.minimum(ang, 360 - ang)
        print(f"{name:>10} | {len(A):>8} | {len(B):>8} | {len(A.keys() - B.keys()):>6} | {len(B.keys() - A.keys()):>6} | "
              f"{np.median(rel[nz]) * 100:.2f}% / {rel[nz].max() * 100:.2f}% | {np.median(ang):.2f} / {ang.max():.2f}")
        diff = list((A.keys() - B.keys()) | (B.keys() - A.keys()))
        if diff:
            # how close to the connection radius are the differing edges?
            lens = [(A.get(e) or B.get(e))["len"] for e in diff]
            print(f"{'':>13}differing edges: len {min(lens) * EARTH_KM:.3f}-{max(lens) * EARTH_KM:.3f} km")
    for name in ("g2m",):
        qa = ba["comps"][name].graph.get("query_dist")
        print(f"{name} radius A/B: {qa}")


if __name__ == "__main__":
    main()
