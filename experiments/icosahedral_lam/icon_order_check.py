"""Do two level-7 domains list their cells (ICON index order, as in the datastores)
and mesh nodes (sorted vertex ids) in the same lattice order?"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).parent))
from icon_graph_reuse import Lattice  # noqa: E402
from icon_mesh_level7 import EXPS, TriangleTree, load_domains  # noqa: E402

doms = sys.argv[1:] or ["domain23", "domain71"]
ns = load_domains(EXPS / "data/domains.level7.py")
grid = xr.open_dataset(EXPS / "data/grid_topo.nc")
tree = TriangleTree(grid, max_level=7)
seqs = {}
for name in doms:
    dom = tree.domain_from_slices(ns["domains"][name]["cells"], 7)
    cells = dom.cells()  # index order, as mllam-data-prep selects the slices
    lat = Lattice(dict(grid=grid, cells=cells, tree=tree, dom_level=7))
    cell_keys = [tuple(sorted(lat.vertex_key[v] for v in vv)) for vv in lat.voc]
    mesh = {}
    for k in (4, 3, 2, 1):
        sub = tree.domain_from_slices(dom.slices, k)
        used = np.unique(tree.levels[k]["corners"][sub.triangles])
        mesh[k] = [lat.vertex_key[int(v)] for v in used]
    seqs[name] = (cell_keys, mesh)
    print(f"{name}: slices {[(s.start, s.stop) for s in dom.slices][:3]}...")
(a_cells, a_mesh), (b_cells, b_mesh) = seqs[doms[0]], seqs[doms[1]]
same = np.mean([x == y for x, y in zip(a_cells, b_cells)])
print(f"cells in the same lattice position at the same index: {100 * same:.1f}%")
for k in a_mesh:
    print(f"tree level {k}: mesh nodes in the same order: {100 * np.mean([x == y for x, y in zip(a_mesh[k], b_mesh[k])]):.1f}%")
# is the order within each level-7 triangle the same (relative to the triangle)?
