"""
Plot the ICON-coarsened hierarchical graph of a level-7 domain with
weather-model-graphs' own plotting (wmg.visualise.nx_draw_with_pos_and_attr),
following the hierarchical example in WMG's docs/creating_the_graph.ipynb.

networkx draws every edge as a curved arrow, which is far too slow for the
~600k edges of the whole domain, so all panels except the overview of the
coarsest level show node-induced subgraphs in small boxes at the domain corner.

usage (from mllam-exps-ShCu):
    PYTHONPATH=<weather-model-graphs>/src \
        uv run python <weather-model-graphs>/experiments/icosahedral_lam/icon_mesh_level7_wmgplot.py --domain domain23
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from icon_mesh_level7 import build_domain_graph  # noqa: E402

import weather_model_graphs as wmg  # noqa: E402


def add_direction(m2m):
    """Edge attribute `direction` (same/up/down) as in WMG's rectilinear hierarchy.
    Same-level edges have an int `level`, inter-level edges "<from>_to_<to>"
    (level 0 = coarsest, so up = towards a smaller level number)."""
    for u, v, d in m2m.edges(data=True):
        lv = d["level"]
        if isinstance(lv, str):
            a, b = (int(x) for x in lv.split("_to_"))
            d["direction"] = "up" if b < a else "down"
        else:
            d["direction"] = "same"


def in_box(g, box):
    x0, x1, y0, y1 = box
    keep = [n for n, p in g.nodes(data="pos") if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
    return g.subgraph(keep).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="domain23")
    ap.add_argument("--levels", type=int, nargs="+", default=[4, 3, 2, 1], help="tree levels, coarsest first")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "mesh_level7_domain23_wmgplot.png")
    args = ap.parse_args()

    b = build_domain_graph(args.domain, args.levels)
    comps, clat = b["comps"], b["clat"]
    m2m = comps["m2m"]
    add_direction(m2m)

    # the docs' recipe: split m2m by direction, and the same-level part by level
    parts = {f"m2m_{k}": g for k, g in wmg.split_graph_by_edge_attribute(m2m, attr="direction").items()}
    same_by_level = wmg.split_graph_by_edge_attribute(parts["m2m_same"], attr="level")
    print({k: g.number_of_edges() for k, g in parts.items()})

    # boxes at the western corner of the domain
    pos = np.array([p for _, p in m2m.nodes(data="pos")])
    corner = pos[np.argmin(pos[:, 0])]
    big = (corner[0] - 0.004, corner[0] + 0.14, corner[1] - 0.004, corner[1] + 0.10)
    small = (corner[0] + 0.02, corner[0] + 0.065, corner[1] + 0.005, corner[1] + 0.04)
    aspect = 1 / np.cos(np.deg2rad(clat.mean()))
    coarsest = 0

    fig, axes = plt.subplots(2, 3, figsize=(21, 14))
    panels = [
        ("m2m same-level, coarsest level (whole domain)", same_by_level[coarsest], None,
         dict(node_color_attr="level", node_size=8, width=0.6, arrowsize=4)),
        ("m2m_same (all levels)", in_box(parts["m2m_same"], big), big,
         dict(edge_color_attr="level", node_color_attr="level", node_size=10, width=0.7, arrowsize=5)),
        ("m2m_up", in_box(parts["m2m_up"], big), big,
         dict(edge_color_attr="level", node_color_attr="level", node_size=14, width=0.7, arrowsize=6)),
        ("m2m_down", in_box(parts["m2m_down"], big), big,
         dict(edge_color_attr="level", node_color_attr="level", node_size=14, width=0.7, arrowsize=6)),
        ("g2m", in_box(comps["g2m"], small), small,
         dict(edge_color_attr="len", node_color_attr="type", node_size=8, width=0.5, arrowsize=4)),
        ("m2g", in_box(comps["m2g"], small), small,
         dict(edge_color_attr="len", node_color_attr="type", node_size=8, width=0.5, arrowsize=4)),
    ]
    for ax, (title, g, box, kw) in zip(axes.flatten(), panels):
        # drop nodes without edges in this view (e.g. grid nodes in m2m-only parts)
        g = g.subgraph([n for n in g.nodes if g.degree(n) > 0]).copy()
        print(f"{title}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
        wmg.visualise.nx_draw_with_pos_and_attr(g, ax=ax, **kw)
        ax.set_title(f"{title}\n{g.number_of_nodes()} nodes, {g.number_of_edges()} edges", fontsize=11)
        ax.set_aspect(aspect)
        if box is not None:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
    for box, ls in [(big, "-"), (small, "--")]:
        axes[0, 0].add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                       fill=False, ec="crimson", lw=1.2, ls=ls, zorder=10))
    for box, ls in [(small, "--")]:
        for ax in axes[0, 1:]:
            ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                   fill=False, ec="crimson", lw=1.2, ls=ls, zorder=10))
    fig.suptitle(f"{args.domain} (level {b['dom_level']}): ICON-coarsened hierarchical graph, tree levels "
                 f"{', '.join(map(str, args.levels))} (WMG level 0 = coarsest), drawn with "
                 "wmg.visualise.nx_draw_with_pos_and_attr", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
