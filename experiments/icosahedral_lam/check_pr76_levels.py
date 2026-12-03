"""Which hierarchy level does PR #76 connect the grid to?

Component graphs are relabelled, so mesh nodes are identified by position,
not by node id.
"""
import warnings

import numpy as np
from scipy.spatial import cKDTree

import weather_model_graphs as wmg

SPLITS = 4
rng = np.random.default_rng(0)
lon = rng.uniform(0, 40, 300)
lat = rng.uniform(40, 70, 300)
coords = np.stack([lon, lat], axis=1)


def xyz(lonlat):
    lon, lat = np.deg2rad(lonlat[:, 0]), np.deg2rad(lonlat[:, 1])
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


for m2g in ["nearest_neighbours", "containing_triangle"]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            comps = wmg.create.create_all_graph_components(
                coords=coords, mesh_layout="icosahedral",
                mesh_layout_kwargs=dict(hierarchical=True, max_subdivisions=SPLITS),
                m2m_connectivity="hierarchical",
                g2m_connectivity="nearest_neighbours", g2m_connectivity_kwargs=dict(max_num_neighbours=3),
                m2g_connectivity=m2g,
                m2g_connectivity_kwargs=dict(max_num_neighbours=3) if m2g == "nearest_neighbours" else {},
                return_components=True,
            )
    except Exception as e:
        print(f"m2g={m2g}: {type(e).__name__}: {e}")
        continue
    m2m = comps["m2m"]
    levels = sorted({lvl for _, lvl in m2m.nodes(data="level")})
    tree = {l: cKDTree(xyz(np.array([p for _, p in m2m.nodes(data="pos") if False] or
                                     [m2m.nodes[n]["pos"] for n, lv in m2m.nodes(data="level") if lv == l])))
            for l in levels}
    sizes = {l: tree[l].n for l in levels}

    def mesh_levels(g):
        pos = np.array([g.nodes[n]["pos"] for n, t in g.nodes(data="type") if t == "mesh"])
        # a node belongs to every level that has a node at its position (levels are nested),
        # so report the coarsest level that contains *all* connected nodes
        hit = {l: int((tree[l].query(xyz(pos))[0] < 1e-9).sum()) for l in levels}
        return len(pos), hit

    for name in ["g2m", "m2g"]:
        n, hit = mesh_levels(comps[name])
        print(f"m2g={m2g}: {name} uses {n} mesh nodes; of these, at positions present in level "
              + ", ".join(f"{l} ({sizes[l]} nodes): {hit[l]}" for l in levels))
