# Regional triangular meshes: experiments

Scripts behind mllam/weather-model-graphs#160. They use this branch's experimental layouts:
- `mesh_layout="icosahedral"` with `crop_to_grid_nodes_convex_hull`, `rotate_face_to_point`, `num_levels`, ... (`cc1af58`): regional icosahedral meshes.
- `mesh_layout="triangular_hierarchy"` (`79d1938`): user-supplied nested triangle levels, e.g. an ICON grid coarsened along its bisection hierarchy.

The ICON examples need a checkout of [mllam-exps-ShCu](https://github.com/observingClouds/mllam-exps-ShCu) for:
- the grid topology (`data/grid_topo.nc`, from its DVC stage `get_grid_topology`);
- the domain definitions (`data/domains*.py`);
- `src/icon_domains.py:TriangleTree`, which recovers ICON's bisection hierarchy.

Set `MLLAM_EXPS_SHCU` to its path (default `~/repos/mllam-exps-ShCu`). Run the scripts from inside it, with this branch on the path:

```bash
cd $MLLAM_EXPS_SHCU
export PYTHONPATH=<weather-model-graphs>/src
E=<weather-model-graphs>/experiments/icosahedral_lam
```

## ICON grid coarsened along its bisection hierarchy

| script | what it does |
|---|---|
| `icon_mesh_domain01.py` | Builds the mesh for domain01 (8 level-8 triangles, 524,288 cells) from tree levels 3/2/1 and compares it with the neural-lam icosahedral graph. Results: `report_icon_domain01.txt` |
| `icon_mesh_level7.py` | Builds the graph of a level-7 domain (default `domain23`, tree levels 4/3/2/1) and plots all mesh levels with matplotlib. `build_domain_graph()` is reused by the scripts below |
| `icon_mesh_level7_wmgplot.py` | The same graph, plotted with `wmg.visualise.nx_draw_with_pos_and_attr`, as in `docs/creating_the_graph.ipynb`. Zoomed, because networkx draws every edge as an arrow |
| `icon_graph_reuse.py` | Compares the graphs of two level-7 domains after relabelling every node by its lattice position in the domain. Results: `report_reuse_domain23_domain71.txt` |
| `icon_order_check.py` | Checks whether two domains list cells (ICON index order) and mesh nodes in the same lattice order. Results: `report_order_domain23_domain71.txt` |

```bash
uv run python $E/icon_mesh_domain01.py data/graph/triangular2D_split13_domain01_hierarchical
uv run python $E/icon_mesh_level7.py --domain domain23 --levels 4 3 2 1
uv run python $E/icon_graph_reuse.py domain23 domain71
```

### Can the graph of one domain be reused for another?

The test compares domain23 (13.6°N, 57.8°W) and domain71 (9.7°N, 48.3°W), both level-7 domains with tree levels 4/3/2/1. Each node is labelled by its lattice position in the domain, so the same label means the same place in the parallelogram:

| component | edges | only in one domain | `len` difference (median / max) | `vdiff` direction difference (median / max) |
|---|---|---|---|---|
| m2m (same level + up/down) | 208,134 | 0 | 1.2% / 3.2% | 1.0° / 2.4° |
| g2m (radius 0.8 × longest edge) | 393,216 | 0 | 1.5% / 3.8% | 1.5° / 2.4° |
| m2g (ancestor triangle) | 393,216 | 0 | 1.5% / 3.8% | 1.5° / 2.4° |

- **Structure:** identical. Every component has the same edges after relabelling, including the radius-based g2m for this pair.
- **Edge features:** differ by a few per cent (ICON's cell sizes and orientations vary over the grid), so they should be recomputed per domain or the difference accepted.
- **Node order:** differs. ICON numbers cells and vertices differently in each domain (0% at the same index), so reusing the edge indices needs a per-domain permutation into a common (lattice) order of grid cells and mesh nodes.
- **Lattice labels:** found by walking the cell edges from the western acute corner. A straight-line lattice fit doesn't work: positions deviate by up to 2.8 vertex spacings from one.

## Icosahedral mesh vs. neural-lam (`build_triangular_graph`)

| script | what it does |
|---|---|
| `compare_domain.py` | Rebuilds neural-lam's split13/3-level graph of domain01 with the regional icosahedral layout and compares node and edge sets. Results: `report_domain01.txt` |
| `base_rotation.py` | Finds the rotation that maps trimesh's icosphere onto GraphCast's icosahedron |
| `nl_icosahedral_mesh.py` | Copy of the GraphCast/neural-lam icosahedral mesh code (Apache 2.0, DeepMind) used for that |
| `analyse_m2g.py`, `tm_candidates.py`, `tm_scale.py` | neural-lam's m2g (`trimesh.proximity.closest_point`) picks a neighbouring triangle for about half the grid points at 13 splits. The cause is an absolute tolerance in `trimesh.triangles.closest_point` |
| `check_pr76_levels.py`, `scaling_pr76.py` | PR #76: the level the grid connects to, and how cost grows with the number of splits |
