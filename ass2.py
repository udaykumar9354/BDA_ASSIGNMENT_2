"""

Assignment 2 Starter Code

Big Data Analytics – Apache Spark (Without Graph Libraries)

Dataset: https://snap.stanford.edu/data/wiki-Vote.html

"""

from pyspark.sql import SparkSession

from pyspark.sql.functions import col, split, col

from itertools import combinations

from collections import defaultdict

import random
# -------------------------------------------------------

# 1. Spark Session

# -------------------------------------------------------

spark = SparkSession.builder \
    .appName("WikiVoteGraphAnalysis_NoGraphLibs") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# -------------------------------------------------------

# 2. Load and preprocess data

# -------------------------------------------------------

file_path = "Wiki-Vote.txt"  

raw_edges = spark.read.text(file_path) \
    .filter(~col("value").startswith("#"))


edges_df = raw_edges.select(
    split(col("value"), "\t")[0].cast("int").alias("src"),
    split(col("value"), "\t")[1].cast("int").alias("dst")
).cache()


vertices_df = edges_df.select(col("src").alias("id")).union(

    edges_df.select(col("dst").alias("id"))

).distinct().cache()

print(f"\nNodes: {vertices_df.count()}\n")
print(f"Edges: {edges_df.count()}\n")

# -------------------------------------------------------

# 3. Weakly Connected Components (WCC)

# -------------------------------------------------------

def compute_wcc(vertices_df, edges_df):
    """
    Compute Weakly Connected Components (WCC) using Union-Find (Disjoint Set Union).
    Treat edges as undirected.
    """

    undirected_edges = edges_df.union(
        edges_df.select(col("dst").alias("src"), col("src").alias("dst"))
    ).cache()

    edges_list = undirected_edges.select("src", "dst").rdd.map(tuple).collect()
    vertices_list = vertices_df.select("id").rdd.flatMap(lambda x: x).collect()

    parent = {v: v for v in vertices_list}

    def find(u):
        if parent[u] != u:
            parent[u] = find(parent[u])
        return parent[u]

    def union(u, v):
        pu, pv = find(u), find(v)
        if pu != pv:
            parent[pv] = pu 

    for u, v in edges_list:
        union(u, v)

    labels = [(v, find(v)) for v in vertices_list]
    labels_df = spark.createDataFrame(labels, ["id", "label"])

    component_sizes = labels_df.groupBy("label").count().orderBy(col("count").desc())
    largest_label = component_sizes.first()["label"]
    largest_nodes = component_sizes.first()["count"]
    total_nodes = vertices_df.count()

    largest_nodes_df = labels_df.filter(col("label") == largest_label).select("id")
    wcc_edges = edges_df.join(
        largest_nodes_df.withColumnRenamed("id", "src"), "src"
    ).join(
        largest_nodes_df.withColumnRenamed("id", "dst"), "dst"
    )
    largest_edges = wcc_edges.count()
    total_edges = edges_df.count()
    edge_fraction = largest_edges / total_edges

    print(f"Nodes in largest WCC\n{largest_nodes:,} ({largest_nodes/total_nodes:.3f})\n")
    print(f"Edges in largest WCC\n{largest_edges:,} ({edge_fraction:.3f})\n")

    return labels_df


# -------------------------------------------------------

# 4. Strongly Connected Components (SCC)

# -------------------------------------------------------

def compute_scc(vertices_df, edges_df):
    """
    Compute Strongly Connected Components (SCC) using Kosaraju's algorithm.
    Returns a DataFrame with 'id' and 'scc_id' columns.
    """


    adj = edges_df.rdd.map(lambda row: (row.src, row.dst)).groupByKey().mapValues(list).collectAsMap()
    rev_adj = edges_df.rdd.map(lambda row: (row.dst, row.src)).groupByKey().mapValues(list).collectAsMap()

    vertices = vertices_df.rdd.flatMap(lambda x: x).collect()
    visited = set()
    finish_order = []

    def dfs1(u):
        visited.add(u)
        for v in adj.get(u, []):
            if v not in visited:
                dfs1(v)
        finish_order.append(u)

    for v in vertices:
        if v not in visited:
            dfs1(v)

    visited.clear()
    scc_id = 0
    scc_labels = {}

    def dfs2(u, scc_id):
        visited.add(u)
        scc_labels[u] = scc_id
        for v in rev_adj.get(u, []):
            if v not in visited:
                dfs2(v, scc_id)

    for u in reversed(finish_order):
        if u not in visited:
            dfs2(u, scc_id)
            scc_id += 1

    scc_df = spark.createDataFrame([(k, v) for k, v in scc_labels.items()], ["id", "scc_id"])

    component_sizes = scc_df.groupBy("scc_id").count().orderBy(col("count").desc())
    largest_scc_id = component_sizes.first()["scc_id"]
    largest_nodes = component_sizes.first()["count"]
    total_nodes = vertices_df.count()

    largest_nodes_df = scc_df.filter(col("scc_id") == largest_scc_id).select("id")
    scc_edges = edges_df.join(
        largest_nodes_df.withColumnRenamed("id", "src"), "src"
    ).join(
        largest_nodes_df.withColumnRenamed("id", "dst"), "dst"
    )
    largest_edges = scc_edges.count()
    total_edges = edges_df.count()
    edge_fraction = largest_edges / total_edges

    print(f"Nodes in largest SCC\n{largest_nodes:,} ({largest_nodes/total_nodes:.3f})\n")
    print(f"Edges in largest SCC\n{largest_edges:,} ({edge_fraction:.3f})\n")

    return scc_df

# -------------------------------------------------------

# 5. Triangle Counting

# -------------------------------------------------------

def count_triangles(edges_df):
    """
    Count triangles, average clustering coefficient,
    and fraction of closed triangles = triangles / triplets.
    """

    adj = defaultdict(set)
    edges = edges_df.rdd.map(lambda r: (int(r.src), int(r.dst))).collect()

    for u, v in edges:
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)

    nodes = set(adj.keys())

    total_local_triangles = 0
    clustering_sum = 0.0
    total_triplets = 0  

    for u in nodes:
        nbrs = adj[u]
        k = len(nbrs)
        if k < 2:
            continue

        local_triangles = 0
        for v, w in combinations(nbrs, 2):
            if w in adj[v]:
                local_triangles += 1

        total_local_triangles += local_triangles

        possible_pairs = k * (k - 1) / 2
        total_triplets += possible_pairs
        clustering_sum += (local_triangles / possible_pairs)

    num_triangles = total_local_triangles // 3
    avg_clustering = clustering_sum / len(nodes)

    closed_fraction = num_triangles / total_triplets if total_triplets > 0 else 0.0

    print(f"Number of triangles\n{num_triangles:,}\n")
    print(f"Average clustering coefficient\n{avg_clustering:.4f}\n")
    print(f"Fraction of closed triangles\n{closed_fraction:.5f}\n")

    return num_triangles, avg_clustering, closed_fraction


# -------------------------------------------------------

# 6. Diameter & Effective Diameter

# -------------------------------------------------------

def bfs_shortest_paths(edges_df, start_vertex):
    """
    BFS from start vertex using iterative joins.
    Returns a dict: vertex -> shortest distance from start_vertex.
    """

    vertices = edges_df.select("src").union(edges_df.select("dst")).distinct()
    visited = set([start_vertex])
    frontier = spark.createDataFrame([(start_vertex, 0)], ["id", "dist"])
    distances = {start_vertex: 0}

    while True:
        nbrs = edges_df.join(frontier, edges_df.src == frontier.id, "inner") \
            .select(edges_df.dst.alias("id"), (frontier.dist + 1).alias("dist")) \
            .distinct()
        nbrs = nbrs.filter(~col("id").isin(list(visited)))
        new_nbrs = nbrs.collect()
        if not new_nbrs:
            break
        for row in new_nbrs:
            visited.add(row.id)
            distances[row.id] = row.dist
        frontier = spark.createDataFrame([(row.id, row.dist) for row in new_nbrs], ["id", "dist"])
    return distances

def compute_diameter_and_effective(edges_df, sample_vertices=None):
    """
    Approximate diameter & effective diameter.
    Uses BFS from a sample of vertices.
    Returns (diameter, effective_diameter).
    """
    vertices = edges_df.select("src").union(edges_df.select("dst")).distinct()
    vertex_list = vertices.rdd.flatMap(lambda x: x).collect()

    if sample_vertices is None:
        sample_size = min(30, len(vertex_list))
        sample_vertices = random.sample(vertex_list, sample_size)
    else:
        sample_vertices = [v for v in sample_vertices if v in vertex_list]

    all_distances = []
    for v in sample_vertices:
        dists = bfs_shortest_paths(edges_df, v)
        all_distances.extend(dists.values())


    diameter = max(all_distances)
    sorted_dists = sorted(all_distances)
    eff_idx = int(0.9 * len(sorted_dists)) - 1
    effective_diameter = sorted_dists[eff_idx] if eff_idx >= 0 else diameter

    print(f"Diameter (max shortest path): {diameter}\n")
    print(f"Effective diameter (90th percentile): {effective_diameter:.2f}")

    return diameter, effective_diameter

# -------------------------------------------------------

# 7. Main execution

# -------------------------------------------------------

if __name__ == "__main__":

    # Example usage once implemented:

    wcc_result = compute_wcc(vertices_df, edges_df)

    scc_result = compute_scc(vertices_df, edges_df)

    triangle_count, avg_clustering, closed_fraction = count_triangles(edges_df)

    diameter, eff_diameter = compute_diameter_and_effective(edges_df)

    spark.stop()