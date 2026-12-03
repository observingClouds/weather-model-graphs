"""
Build the ICON-coarsened hierarchical mesh (WMG mesh_layout="triangular_hierarchy")
for one level-7 domain of mllam-exps-ShCu/data/domains.level7.py and plot it.

usage (from mllam-exps-ShCu):
    PYTHONPATH=<weather-model-graphs>/src \
        uv run python <weather-model-graphs>/experiments/icosahedral_lam/icon_mesh_level7.py --domain domain23
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

# checkout of https://github.com/observingClouds/mllam-exps-ShCu (grid topology, domains, TriangleTree)
EXPS = Path(os.environ.get("MLLAM_EXPS_SHCU", Path.home() / "repos" / "mllam-exps-ShCu"))
sys.path.insert(0, str(EXPS / "src"))
from icon_domains import TriangleTree  # noqa: E402

import weather_model_graphs as wmg  # noqa: E402

EARTH_KM = 6371.229
# styles by rank from the finest level (0 = finest)
COLORS = ["#2a9d55", "#d9822b", "#1f4e9c", "#7b3fa0", "#b8336a"]
ZOOM_LW = [0.7, 1.5, 2.4, 3.2, 4.0]
ZOOM_MS = [3, 5.5, 8, 10.5, 13]
PANEL_LW = [0.15, 0.35, 0.6, 0.8, 1.0]


def lonlat_to_xyz(lon_deg, lat_deg):
    lon, lat = np.deg2rad(np.asarray(lon_deg, np.float64)), np.deg2rad(np.asarray(lat_deg, np.float64))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def load_domains(path):
    ns = {}
    exec(Path(path).read_text(), ns)
    return ns


def build_domain_graph(domain, levels, domains_file=str(EXPS / "data/domains.level7.py")):
    """
    WMG graph components for one domain, with the mesh levels coarsened from
    the ICON grid along its bisection hierarchy (tree levels, coarsest first).

    Returns a dict with the components and the inputs used to build them.
    """
    ns = load_domains(domains_file)
    dom_level = ns["level"]
    grid = xr.open_dataset(EXPS / "data/grid_topo.nc")
    tree = TriangleTree(grid, max_level=max(dom_level, max(levels)))
    vxyz = lonlat_to_xyz(tree.vlon, tree.vlat)
    dom = tree.domain_from_slices(ns["domains"][domain]["cells"], dom_level)
    cells = dom.cells()
    clon, clat = np.rad2deg(grid.clon.values[cells]), np.rad2deg(grid.clat.values[cells])
    print(f"{domain} (level {dom_level}): {len(dom.triangles)} triangles, {len(cells)} cells, "
          f"centre {clat.mean():.2f}N {clon.mean():.2f}E")

    # mesh levels from the tree, and each cell's ancestor triangle at the finest level
    mesh_levels, finest = [], None
    for k in levels:
        sub = tree.domain_from_slices(dom.slices, k)
        used, faces = np.unique(tree.levels[k]["corners"][sub.triangles], return_inverse=True)
        mesh_levels.append((vxyz[used], faces.reshape(-1, 3)))
        finest = sub.triangles
        print(f"tree level {k}: {len(sub.triangles)} triangles, {len(used)} nodes")
    k_f = levels[-1]
    starts = tree.levels[k_f]["start"][finest]
    order = np.argsort(starts)
    face_of_cell = order[np.searchsorted(starts[order], cells, side="right") - 1]

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comps = wmg.create.create_all_graph_components(
            coords=np.stack([clon, clat], axis=1),
            mesh_layout="triangular_hierarchy",
            mesh_layout_kwargs=dict(mesh_levels=mesh_levels),
            m2m_connectivity="hierarchical",
            g2m_connectivity="within_radius",
            g2m_connectivity_kwargs=dict(rel_max_dist=0.8),
            m2g_connectivity="containing_triangle",
            m2g_connectivity_kwargs=dict(grid_face_index=face_of_cell),
            return_components=True,
        )
    print(f"wmg build: {time.perf_counter() - t0:.0f} s")
    return dict(comps=comps, grid=grid, tree=tree, cells=cells, clon=clon, clat=clat,
                mesh_levels=mesh_levels, face_of_cell=face_of_cell, dom_level=dom_level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains-file", default=str(EXPS / "data/domains.level7.py"))
    ap.add_argument("--domain", default="domain23")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 3, 2, 1], help="tree levels, coarsest first")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "mesh_level7_domain23.png")
    args = ap.parse_args()

    b = build_domain_graph(args.domain, args.levels, args.domains_file)
    comps, grid, tree, cells = b["comps"], b["grid"], b["tree"], b["cells"]
    clon, clat, mesh_levels, face_of_cell = b["clon"], b["clat"], b["mesh_levels"], b["face_of_cell"]
    dom_level = b["dom_level"]
    m2m, m2g = comps["m2m"], comps["m2g"]
    nlev = len(args.levels)

    pos = {n: np.asarray(p) for n, p in m2m.nodes(data="pos")}
    level_of = dict(m2m.nodes(data="level"))
    for lv in range(nlev):
        n_nodes = sum(1 for v in level_of.values() if v == lv)
        n_edges = sum(1 for *_, e in m2m.edges(data="level") if e == lv)
        lens = np.array([d["len"] for _, _, d in m2m.edges(data=True) if d["level"] == lv]) * EARTH_KM
        print(f"wmg level {lv} (tree level {args.levels[lv]}): {n_nodes} nodes, {n_edges} edges, "
              f"edge {lens.min():.2f}-{lens.max():.2f} km")
    n_up = sum(1 for *_, e in m2m.edges(data="level") if isinstance(e, str))
    print(f"up+down edges: {n_up}; g2m edges: {comps['g2m'].number_of_edges()}; "
          f"m2g edges: {m2g.number_of_edges()} ({m2g.number_of_edges() / len(cells):.2f} per cell)")

    def segments(lv):
        return np.array([[pos[u], pos[v]] for u, v, e in m2m.edges(data="level") if e == lv and u < v])

    # ---------------------------------------------------------------- figure
    lat0 = clat.mean()
    fig = plt.figure(figsize=(4.5 * nlev + 2, 11.5))
    gs = fig.add_gridspec(2, nlev, height_ratios=[1, 1.5])
    outline = None
    # domain outline = boundary edges of the coarsest level (edges in one face only)
    v0, f0 = mesh_levels[0]
    e = np.sort(np.concatenate([f0[:, [0, 1]], f0[:, [1, 2]], f0[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    ll0 = np.stack([np.rad2deg(np.arctan2(v0[:, 1], v0[:, 0])), np.rad2deg(np.arcsin(v0[:, 2]))], axis=1)
    outline = ll0[ue[cnt == 1]]

    for i, lv in enumerate(range(nlev)):
        ax = fig.add_subplot(gs[0, i])
        r = nlev - 1 - lv
        ax.add_collection(LineCollection(segments(lv), colors=COLORS[r], linewidths=PANEL_LW[r]))
        ax.add_collection(LineCollection(outline, colors="k", linewidths=1))
        n_nodes = sum(1 for v in level_of.values() if v == lv)
        ax.set_title(f"level {nlev - 1 - lv} (tree level {args.levels[lv]}, {4 ** args.levels[lv]} cells/triangle)\n"
                     f"{n_nodes} nodes", fontsize=10)
        ax.autoscale()
        ax.set_aspect(1 / np.cos(np.deg2rad(lat0)))
        ax.tick_params(labelsize=8)

    # zoom on a corner: ICON cells + all mesh levels + up edges + m2g of a few cells
    ax = fig.add_subplot(gs[1, :])
    corner = outline.reshape(-1, 2)[np.argmin(outline.reshape(-1, 2)[:, 0])]
    box = (corner[0] - 0.006, corner[0] + 0.34, corner[1] - 0.005, corner[1] + 0.115)
    voc = grid.vertex_of_cell.values[:, cells].T - 1
    tri_ll = np.stack([tree.vlon[voc], tree.vlat[voc]], axis=-1)
    sel = ((tri_ll[..., 0].mean(1) > box[0]) & (tri_ll[..., 0].mean(1) < box[1])
           & (tri_ll[..., 1].mean(1) > box[2]) & (tri_ll[..., 1].mean(1) < box[3]))
    ax.add_collection(PolyCollection(tri_ll[sel], facecolors="none", edgecolors="0.75", linewidths=0.3))
    ax.plot(clon[sel], clat[sel], ".", ms=1.2, color="0.55", label="ICON cell centres (grid)")
    for lv in range(nlev):
        segs = segments(lv)
        inbox = ((segs[..., 0].mean(1) > box[0] - 0.05) & (segs[..., 0].mean(1) < box[1] + 0.05)
                 & (segs[..., 1].mean(1) > box[2] - 0.05) & (segs[..., 1].mean(1) < box[3] + 0.05))
        r = nlev - 1 - lv
        z = 4 + 2 * r  # coarsest level on top
        ax.add_collection(LineCollection(segs[inbox], colors=COLORS[r], linewidths=ZOOM_LW[r], zorder=z,
                                         label=f"mesh level {nlev - 1 - lv} (tree level {args.levels[lv]})"))
        p = np.array([pos[n] for n, v in level_of.items() if v == lv])
        ax.plot(p[:, 0], p[:, 1], "o", ms=ZOOM_MS[r], color=COLORS[r], mec="w", mew=0.6, zorder=z + 1)
    # m2g for a handful of cells near the box centre
    targets = [(0.09, 0.05), (0.19, 0.08), (0.27, 0.025)]  # offsets from the corner, inside the domain
    picks = np.array([np.argmin((clon - corner[0] - dx) ** 2 + (clat - corner[1] - dy) ** 2) for dx, dy in targets])
    fv, ff = mesh_levels[-1]
    fll = np.stack([np.rad2deg(np.arctan2(fv[:, 1], fv[:, 0])), np.rad2deg(np.arcsin(fv[:, 2]))], axis=1)
    ax.add_collection(PolyCollection(fll[ff[face_of_cell[picks]]], facecolors="crimson", alpha=0.18,
                                     edgecolors="none", zorder=2, label="containing (ancestor) triangle"))
    gpos = {n: np.asarray(p) for n, p in m2g.nodes(data="pos")}
    gtype = dict(m2g.nodes(data="type"))
    picked = {tuple(np.round([clon[i], clat[i]], 9)) for i in picks}
    m2g_segs = [[gpos[u], gpos[v]] for u, v in m2g.edges if tuple(np.round(gpos[v], 9)) in picked and gtype[u] == "mesh"]
    ax.add_collection(LineCollection(m2g_segs, colors="crimson", linewidths=1.3, zorder=13, label="m2g edges (3 example cells)"))
    ax.plot(clon[picks], clat[picks], "*", ms=12, color="crimson", mec="w", mew=0.6, zorder=14)
    ax.add_collection(LineCollection(outline, colors="k", linewidths=1.5, zorder=15))
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(lat0)))
    ax.set_title("zoom at the western corner: ICON R2B13 cells (grey) and the nested mesh levels", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95).set_zorder(20)
    ax.tick_params(labelsize=8)

    fig.suptitle(f"Hierarchical mesh from the ICON grid: level-{dom_level} {args.domain} "
                 f"({len(cells):,} cells, centre {clat.mean():.2f}°N {-clon.mean():.2f}°W)", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
