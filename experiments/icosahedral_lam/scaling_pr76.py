"""Time/memory of PR #76's global hierarchical icosahedral mesh as a function of subdivisions."""
import resource, sys, time
from weather_model_graphs.create.mesh.layouts.icosahedral import create_hierarchical_icosahedral_mesh_graph
n = int(sys.argv[1])
t0 = time.perf_counter()
g = create_hierarchical_icosahedral_mesh_graph(max_subdivisions=n)
dt = time.perf_counter() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
print(f"max_subdivisions={n}: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges, {dt:.1f} s, peak RSS {rss:.2f} GiB")
