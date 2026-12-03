"""
Build a hierarchical mesh for domain01 by coarsening the ICON grid along its
bisection hierarchy (TriangleTree from mllam-exps-ShCu/src/icon_domains.py)
and compare it with the neural-lam triangular graph (icosahedral, 13 splits,
3 levels).

usage (from mllam-exps-ShCu, WMG on PYTHONPATH):
    PYTHONPATH=<weather-model-graphs>/src \
        uv run python <weather-model-graphs>/experiments/icosahedral_lam/icon_mesh_domain01.py \
        data/graph/triangular2D_split13_domain01_hierarchical --levels 3 2 1
"""
import argparse
import os
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from scipy.spatial import cKDTree

# checkout of https://github.com/observingClouds/mllam-exps-ShCu (grid topology, domains, TriangleTree)
EXPS = Path(os.environ.get("MLLAM_EXPS_SHCU", Path.home() / "repos" / "mllam-exps-ShCu"))
sys.path.insert(0, str(EXPS / "src"))
from icon_domains import TriangleTree  # noqa: E402

import weather_model_graphs as wmg  # noqa: E402

EARTH_KM = 6371.229


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.deg2rad(np.asarray(lon_deg, np.float64)), np.deg2rad(np.asarray(lat_deg, np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def load_domains(path):
    ns = {}
    exec(Path(path).read_text(), ns)
    return ns["domains"]


def exact_bary(p, a, b, c):
    """Barycentric weights of the radial projection of p onto the plane abc (vectorised)."""
    n = np.cross(b - a, c - a)
    q = p * (np.einsum("ij,ij->i", a, n) / np.einsum("ij,ij->i", p, n))[:, None]
    area = lambda x, y, z: np.einsum("ij,ij->i", np.cross(y - x, z - x), n)  # noqa: E731
    tot = area(a, b, c)
    return np.stack([area(q, b, c), area(a, q, c), area(a, b, q)], axis=1) / tot[:, None]


def edge_stats_km(xyz, edges):
    d = np.linalg.norm(xyz[edges[0]] - xyz[edges[1]], axis=1) * EARTH_KM
    return dict(min=float(d.min()), median=float(np.median(d)), max=float(d.max()))


def degree_hist(idx, n):
    c = np.bincount(idx, minlength=n)
    u, k = np.unique(c, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir", type=Path)
    ap.add_argument("--domain", default="domain01")
    ap.add_argument("--levels", type=int, nargs="+", default=[3, 2, 1], help="tree levels, coarsest first")
    ap.add_argument("--g2m-rel", type=float, default=0.8)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    report = dict(levels=args.levels)
    L = lambda n: torch.load(args.ref_dir / f"{n}.pt", weights_only=False)  # noqa: E731

    # ---------------------------------------------------------------- ICON hierarchy
    t0 = time.perf_counter()
    grid = xr.open_dataset(EXPS / "data/grid_topo.nc")
    tree = TriangleTree(grid, max_level=max(8, max(args.levels)))
    vxyz = lonlat_to_xyz(tree.vlon, tree.vlat)
    cxyz = lonlat_to_xyz(np.rad2deg(grid.clon.values), np.rad2deg(grid.clat.values))
    dom = tree.domain_from_slices(load_domains(EXPS / "data/domains.py")[args.domain]["cells"], 8)
    dom_cells = dom.cells()
    print(f"tree: {time.perf_counter() - t0:.0f} s; {args.domain}: {len(dom.triangles)} level-8 triangles, {len(dom_cells)} cells")

    # ---------------------------------------------------------------- reference grid -> ICON cells
    grid_lonlat = L("grid_lat_lon").numpy()  # (N, 2) lon, lat (float32)
    m2g_ref = L("m2g_edge_index").numpy()
    num_interior = int(m2g_ref[1].max()) + 1
    gxyz = lonlat_to_xyz(grid_lonlat[:, 0], grid_lonlat[:, 1])
    d, cell_of_point = cKDTree(cxyz).query(gxyz)
    interior_cells = cell_of_point[:num_interior]
    same_set = np.array_equal(np.sort(interior_cells), np.sort(dom_cells))
    print(f"reference grid: {len(gxyz)} points, {num_interior} interior; "
          f"interior = {args.domain} cells: {same_set}; max dist to cell centre {d[:num_interior].max() * EARTH_KM * 1e3:.2f} m; "
          f"boundary points on ICON cell centres: {np.mean(d[num_interior:] * EARTH_KM < 1e-3) * 100:.1f}%")
    report["interior_matches_domain_cells"] = bool(same_set)

    # ---------------------------------------------------------------- mesh levels from the tree
    mesh_levels, level_tris = [], []
    for k in args.levels:
        sub = tree.domain_from_slices(dom.slices, k)
        corners = tree.levels[k]["corners"][sub.triangles]
        used, faces = np.unique(corners, return_inverse=True)
        mesh_levels.append((vxyz[used], faces.reshape(-1, 3)))
        level_tris.append((sub.triangles, used))
        print(f"tree level {k}: {len(sub.triangles)} triangles, {len(used)} vertices")
    nested = all(np.isin(level_tris[i][1], level_tris[i + 1][1]).all() for i in range(len(args.levels) - 1))
    print(f"levels nested (coarse vertices are fine vertices): {nested}")

    # ancestor triangle (finest mesh level) of each interior point
    k_f = args.levels[-1]
    tris_f = level_tris[-1][0]
    starts = tree.levels[k_f]["start"][tris_f]
    stops = tree.levels[k_f]["stop"][tris_f]
    order = np.argsort(starts)
    pos = np.searchsorted(starts[order], interior_cells, side="right") - 1
    face_of_point = order[pos]
    assert np.all(stops[face_of_point] > interior_cells) and np.all(starts[face_of_point] <= interior_cells)

    # does the ancestor contain the cell centre geometrically?
    fv, ff = mesh_levels[-1]
    w = exact_bary(gxyz[:num_interior], *(fv[ff[face_of_point]][:, i] for i in range(3)))
    outside = w.min(axis=1) < -1e-9
    report["ancestor_geometrically_outside"] = float(outside.mean())
    print(f"cell centres geometrically outside their ancestor triangle: {outside.sum()} ({100 * outside.mean():.2f}%), "
          f"min weight {w.min():.3f}")

    # ---------------------------------------------------------------- WMG
    decode_mask = np.zeros(len(gxyz), bool)
    decode_mask[:num_interior] = True
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comps = wmg.create.create_all_graph_components(
            coords=grid_lonlat.astype(np.float64),
            mesh_layout="triangular_hierarchy",
            mesh_layout_kwargs=dict(mesh_levels=mesh_levels),
            m2m_connectivity="hierarchical",
            g2m_connectivity="within_radius",
            g2m_connectivity_kwargs=dict(rel_max_dist=args.g2m_rel),
            m2g_connectivity="containing_triangle",
            m2g_connectivity_kwargs=dict(grid_face_index=face_of_point),
            decode_mask=decode_mask,
            return_components=True,
        )
    build_s = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"wmg build: {build_s:.0f} s, peak RSS {peak:.1f} GiB")
    for wn in caught:
        if "containment" in str(wn.message) or "fallback" in str(wn.message):
            print("warning:", wn.message)
    report.update(build_seconds=build_s, peak_rss_gib=peak)

    m2m = comps["m2m"]
    nlev = len(args.levels)
    # WMG node -> index into mesh_levels[level][0], by position (components may be relabelled)
    node_index = {}
    for wl in range(nlev):
        nodes = [n for n, lv in m2m.nodes(data="level") if lv == wl]
        p = np.array([m2m.nodes[n]["pos"] for n in nodes])
        dd, idx = cKDTree(mesh_levels[wl][0]).query(lonlat_to_xyz(p[:, 0], p[:, 1]))
        assert dd.max() < 1e-9 and len(set(idx.tolist())) == len(nodes) == len(mesh_levels[wl][0])
        node_index.update(zip(nodes, idx.tolist()))

    def lvl_idx(n):
        return m2m.nodes[n]["level"], node_index[n]

    # ---------------------------------------------------------------- reference summary
    ref_mesh = [lonlat_to_xyz(x.numpy()[:, 0], x.numpy()[:, 1]) for x in L("mesh_lat_lon")]  # 0 = finest
    ref_m2m = [x.numpy() for x in L("m2m_edge_index")]
    ref_up = [x.numpy() for x in L("mesh_up_edge_index")]
    rows = []
    for r in range(nlev):
        wl = nlev - 1 - r  # wmg level (0 = coarsest)
        xyz_w = mesh_levels[wl][0]
        e_w = np.array([[lvl_idx(u)[1], lvl_idx(v)[1]] for u, v, lv in m2m.edges(data="level") if lv == wl]).T
        rows.append(dict(
            level=r, tree_level=args.levels[wl],
            nodes=(len(xyz_w), len(ref_mesh[r])),
            faces=(len(mesh_levels[wl][1]), None),
            m2m_edges=(e_w.shape[1], ref_m2m[r].shape[1]),
            edge_km=(edge_stats_km(xyz_w, e_w), edge_stats_km(ref_mesh[r], ref_m2m[r])),
            out_degree=(degree_hist(e_w[0], len(xyz_w)), degree_hist(ref_m2m[r][0], len(ref_mesh[r]))),
        ))
    for r in range(nlev - 1):
        fine_wl, coarse_wl = nlev - 1 - r, nlev - 2 - r
        up = [(lvl_idx(u)[1], lvl_idx(v)[1]) for u, v, lv in m2m.edges(data="level") if lv == f"{fine_wl}_to_{coarse_wl}"]
        up = np.array(up).T
        rows[r]["up_edges"] = (up.shape[1], ref_up[r].shape[1])
        rows[r]["up_per_coarse_node"] = (degree_hist(up[1], len(mesh_levels[coarse_wl][0])),
                                         degree_hist(ref_up[r][1], len(ref_mesh[r + 1])))
    report["levels_table"] = rows

    print("\nlevel (0 = finest) | tree level | nodes wmg / ref | m2m edges wmg / ref | edge km wmg (min/med/max) | ref")
    for row in rows:
        ew, er = row["edge_km"]
        print(f"  {row['level']} | {row['tree_level']} | {row['nodes'][0]} / {row['nodes'][1]} | "
              f"{row['m2m_edges'][0]} / {row['m2m_edges'][1]} | "
              f"{ew['min']:.2f}/{ew['median']:.2f}/{ew['max']:.2f} | {er['min']:.2f}/{er['median']:.2f}/{er['max']:.2f}")
        print(f"      same-level out-degree wmg {row['out_degree'][0]}\n      ref {row['out_degree'][1]}")
        if "up_edges" in row:
            print(f"      up edges wmg {row['up_edges'][0]} / ref {row['up_edges'][1]}; "
                  f"fine nodes per coarse node wmg {row['up_per_coarse_node'][0]}\n      ref {row['up_per_coarse_node'][1]}")

    # ---------------------------------------------------------------- g2m / m2g
    def grid_index(g):
        nodes = [n for n, t in g.nodes(data="type") if t == "grid"]
        p = np.array([g.nodes[n]["pos"] for n in nodes])
        dd, idx = cKDTree(gxyz).query(lonlat_to_xyz(p[:, 0], p[:, 1]))
        assert dd.max() < 1e-9
        return dict(zip(nodes, idx.tolist()))

    g2m = comps["g2m"]
    gmap = grid_index(g2m)
    g2m_grid = np.array([gmap[u] for u, v in g2m.edges])
    g2m_ref = L("g2m_edge_index").numpy()
    per_w = np.bincount(g2m_grid, minlength=len(gxyz))
    per_r = np.bincount(g2m_ref[0], minlength=len(gxyz))
    report["g2m"] = dict(edges=(len(g2m_grid), g2m_ref.shape[1]),
                         unconnected_grid_points=(int((per_w == 0).sum()), int((per_r == 0).sum())),
                         unconnected_interior=(int((per_w[:num_interior] == 0).sum()), int((per_r[:num_interior] == 0).sum())))
    print(f"\ng2m edges wmg {len(g2m_grid)} / ref {g2m_ref.shape[1]}; grid points without g2m edge: "
          f"wmg {report['g2m']['unconnected_grid_points'][0]} / ref {report['g2m']['unconnected_grid_points'][1]} "
          f"(interior: {report['g2m']['unconnected_interior'][0]} / {report['g2m']['unconnected_interior'][1]})")

    m2g = comps["m2g"]
    gmap = grid_index(m2g)
    tgt = np.array([gmap[v] for u, v in m2g.edges])
    per = np.bincount(tgt, minlength=num_interior)
    report["m2g"] = dict(edges=(len(tgt), m2g_ref.shape[1]), edges_per_point=degree_hist(tgt, num_interior))
    print(f"m2g edges wmg {len(tgt)} / ref {m2g_ref.shape[1]}; edges per interior point wmg {report['m2g']['edges_per_point']}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
