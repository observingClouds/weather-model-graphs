"""
Build the domain01 triangular hierarchical graph with weather-model-graphs
(local branch local/ico-lam: PR #58 + PR #76 + experimental regional icosahedral
mesh) and compare it with the graph built by neural-lam's
`build_triangular_graph` (splits=13, levels=3, rotate_ico, g2m_radius=0.8,
hierarchical).

usage: uv run python compare_domain.py <reference graph dir> [--skip-m2g]
"""
import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import nl_icosahedral_mesh as gc  # noqa: E402  (neural-lam's copy of graphcast's mesh code)
from base_rotation import find_base_rotation  # noqa: E402

import weather_model_graphs as wmg  # noqa: E402
from weather_model_graphs.create.mesh.layouts.icosahedral import lat_lon_to_cartesian  # noqa: E402

SPLITS, LEVELS, G2M_RADIUS = 13, 3, 0.8


def lonlat_to_xyz(lonlat):
    return lat_lon_to_cartesian(np.asarray(lonlat[:, 1], dtype=np.float64), np.asarray(lonlat[:, 0], dtype=np.float64))


def edge_set(src, dst):
    return set(zip(src.tolist(), dst.tolist()))


def compare_sets(name, ours, ref, report):
    common = len(ours & ref)
    report[name] = dict(wmg=len(ours), ref=len(ref), common=common, only_wmg=len(ours - ref), only_ref=len(ref - ours))
    print(f"{name:>14}: wmg {len(ours):>9}  ref {len(ref):>9}  only-wmg {len(ours - ref):>7}  only-ref {len(ref - ours):>7}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir", type=Path)
    ap.add_argument("--skip-m2g", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    L = lambda n: torch.load(args.ref_dir / f"{n}.pt", weights_only=False)  # noqa: E731

    grid_lonlat = L("grid_lat_lon").numpy()  # (N, 2) lon in [0, 360], lat; float32
    m2g_ref = L("m2g_edge_index").numpy()
    num_interior = int(m2g_ref[1].max()) + 1
    decode_mask = np.zeros(len(grid_lonlat), dtype=bool)
    decode_mask[:num_interior] = True  # neural-lam stacks interior before boundary
    print(f"grid: {len(grid_lonlat)} points, {num_interior} interior")

    # orientation: graphcast's icosahedron = trimesh icosphere rotated by R_base,
    # and neural-lam's rotate_ico lines up graphcast's face 0 with the grid mean
    ico = gc.get_icosahedron()
    R_base = find_base_rotation(ico.vertices, ico.faces)
    import trimesh

    tm = trimesh.creation.icosphere(subdivisions=0)
    tv = tm.vertices @ R_base.T
    _, tm_index = cKDTree(tv).query(ico.vertices)  # graphcast vertex i == trimesh vertex tm_index[i]
    gc_face0 = set(tm_index[ico.faces[0]].tolist())
    face_index = next(i for i, f in enumerate(tm.faces) if set(f.tolist()) == gc_face0)
    print(f"graphcast face 0 is trimesh face {face_index}")

    # same arithmetic as neural-lam's graph_utils.node_lat_lon_to_cart on float32 input
    phi = np.deg2rad(grid_lonlat[:, 0])
    theta = np.deg2rad(90 - grid_lonlat[:, 1])
    grid_xyz32 = np.stack([np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta)], axis=-1)
    rotate_point = grid_xyz32.mean(axis=0)
    rotate_point = (rotate_point / np.linalg.norm(rotate_point)).astype(np.float64)

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comps = wmg.create.create_all_graph_components(
            coords=grid_lonlat.astype(np.float64),
            mesh_layout="icosahedral",
            mesh_layout_kwargs=dict(
                hierarchical=True,
                max_subdivisions=SPLITS,
                num_levels=LEVELS,
                crop_to_grid_nodes_convex_hull=True,
                # neural-lam's rotate_ico point: mean of the float32 grid
                # vectors (0.05 deg from the float64 mean, enough to shift
                # every node at 13 splits)
                rotate_face_to_point=rotate_point,
                base_rotation=R_base,
                rotate_face_index=face_index,
            ),
            m2m_connectivity="hierarchical",
            g2m_connectivity="within_radius",
            g2m_connectivity_kwargs=dict(rel_max_dist=G2M_RADIUS),
            m2g_connectivity="nearest_neighbour" if args.skip_m2g else "containing_triangle",
            decode_mask=decode_mask,
            return_components=True,
        )
    build_s = time.perf_counter() - t0
    peak_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"wmg build: {build_s:.0f} s, peak RSS {peak_gib:.1f} GiB")
    for w in caught:
        if "containment" in str(w.message):
            print("warning:", w.message)

    report = dict(build_seconds=build_s, peak_rss_gib=peak_gib)
    m2m = comps["m2m"]

    # --- map wmg mesh nodes to reference indices per level (reference: 0 = finest)
    ref_mesh = [x.numpy() for x in L("mesh_lat_lon")]
    node_map = {}  # wmg node -> (ref level, ref index)
    for wl in range(LEVELS):
        rl = LEVELS - 1 - wl
        nodes = [n for n, lvl in m2m.nodes(data="level") if lvl == wl]
        pos = np.array([m2m.nodes[n]["pos"] for n in nodes])
        d, idx = cKDTree(lonlat_to_xyz(ref_mesh[rl])).query(lonlat_to_xyz(pos))
        matched = d < 1e-6
        node_map.update({n: (rl, i) for n, i, ok in zip(nodes, idx, matched) if ok})
        extra = int((~matched).sum())
        ref_only = len(ref_mesh[rl]) - len(set(idx[matched]))
        report[f"nodes_level{rl}"] = dict(wmg=len(nodes), ref=len(ref_mesh[rl]), only_wmg=extra, only_ref=ref_only, max_dist_matched=float(d[matched].max()))
        print(f"nodes level {rl}: wmg {len(nodes):>6}  ref {len(ref_mesh[rl]):>6}  only-wmg {extra}  only-ref {ref_only}  max matched dist {d[matched].max():.1e}")
        for n, p_, ok, dd in zip(nodes, pos, matched, d):
            if not ok:
                deg = sum(1 for _, _, lv in m2m.out_edges(n, data="level") if lv == wl)
                print(f"{'':>16}extra node at lon/lat {p_}, {deg} same-level edges, nearest ref node {dd:.1e} away")

    def mapped(u):
        return node_map.get(u, (None, -1))

    # --- m2m edges per level
    ref_m2m = [x.numpy() for x in L("m2m_edge_index")]
    for rl in range(LEVELS):
        wl = LEVELS - 1 - rl
        ours = {(mapped(u)[1], mapped(v)[1]) for u, v, lvl in m2m.edges(data="level") if lvl == wl}
        ref = edge_set(*ref_m2m[rl])
        compare_sets(f"m2m level {rl}", ours, ref, report)
        extra = ours - ref
        reversed_in_ref = sum((v, u) in ref for u, v in extra)
        one_way_ref = sum((v, u) not in ref for u, v in ref)
        with_unmatched = sum(-1 in e for e in extra)
        report[f"m2m level {rl}"].update(extra_reverse_in_ref=reversed_in_ref, extra_touching_unmatched_node=with_unmatched, ref_one_directional=one_way_ref)
        print(f"{'':>16}extra edges whose reverse is in ref: {reversed_in_ref}; touching an extra node: {with_unmatched}; one-directional edges in ref: {one_way_ref}")

    # --- up/down edges (reference index i connects level i -> i+1, 0 = finest)
    ref_up = [x.numpy() for x in L("mesh_up_edge_index")]
    ref_down = [x.numpy() for x in L("mesh_down_edge_index")]
    for rl in range(LEVELS - 1):
        fine_wl, coarse_wl = LEVELS - 1 - rl, LEVELS - 2 - rl
        up = {(mapped(u)[1], mapped(v)[1]) for u, v, lvl in m2m.edges(data="level") if lvl == f"{fine_wl}_to_{coarse_wl}"}
        down = {(mapped(u)[1], mapped(v)[1]) for u, v, lvl in m2m.edges(data="level") if lvl == f"{coarse_wl}_to_{fine_wl}"}
        compare_sets(f"up {rl}->{rl + 1}", up, edge_set(*ref_up[rl]), report)
        compare_sets(f"down {rl + 1}->{rl}", down, edge_set(*ref_down[rl]), report)

    # --- grid nodes: map by position
    grid_tree = cKDTree(lonlat_to_xyz(grid_lonlat.astype(np.float64)))

    def grid_index_map(g):
        nodes = [n for n, t in g.nodes(data="type") if t == "grid"]
        pos = np.array([g.nodes[n]["pos"] for n in nodes])
        d, idx = grid_tree.query(lonlat_to_xyz(pos))
        assert d.max() < 1e-9
        return dict(zip(nodes, idx.tolist()))

    # components are relabelled, so map their mesh nodes by position as well
    finest_tree = cKDTree(lonlat_to_xyz(ref_mesh[0]))

    def mesh_index_map(g):
        nodes = [n for n, t in g.nodes(data="type") if t == "mesh"]
        pos = np.array([g.nodes[n]["pos"] for n in nodes])
        d, idx = finest_tree.query(lonlat_to_xyz(pos))
        return {n: (i if ok else -1) for n, i, ok in zip(nodes, idx.tolist(), d < 1e-6)}

    g2m = comps["g2m"]
    gmap, mmap = grid_index_map(g2m), mesh_index_map(g2m)
    ours = {(gmap[u], mmap[v]) for u, v in g2m.edges}
    ref = edge_set(*L("g2m_edge_index").numpy())
    compare_sets("g2m", ours, ref, report)
    # where do the differing edges lie relative to the connection radius?
    gx = lonlat_to_xyz(grid_lonlat.astype(np.float64))
    mx = lonlat_to_xyz(ref_mesh[0].astype(np.float64))
    finest = [n for n, lvl in m2m.nodes(data="level") if lvl == LEVELS - 1]
    radius = G2M_RADIUS * max(ln for u, v, ln in m2m.subgraph(finest).edges(data="len"))
    for name, diff in [("only-wmg", ours - ref), ("only-ref", ref - ours)]:
        diff = np.array([e for e in diff if e[1] >= 0])
        if len(diff):
            ratio = np.linalg.norm(gx[diff[:, 0]] - mx[diff[:, 1]], axis=1) / radius
            report["g2m"][f"{name}_dist_over_radius"] = [float(ratio.min()), float(ratio.max())]
            print(f"{'':>16}{name} g2m edges: distance / radius in [{ratio.min():.4f}, {ratio.max():.4f}]")

    if not args.skip_m2g:
        m2g = comps["m2g"]
        gmap, mmap = grid_index_map(m2g), mesh_index_map(m2g)
        ours = {(mmap[u], gmap[v]) for u, v in m2g.edges}
        compare_sets("m2g", ours, edge_set(*m2g_ref), report)
        per_point = np.bincount([gmap[v] for _, v in m2g.edges], minlength=num_interior)
        report["m2g_edges_per_grid_point"] = {int(k): int(c) for k, c in zip(*np.unique(per_point, return_counts=True))}
        print("m2g edges per interior grid point:", report["m2g_edges_per_grid_point"])

    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
