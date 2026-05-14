import random
import numpy as np


def build_random_graph(num_clients, neighbors_per_client, seed=42):
    """
    Build an undirected graph where each client has exactly `neighbors_per_client` neighbors.
    Returns a dictionary: client_id -> list of neighbor_ids.
    """
    random.seed(seed)
    graph = {i: set() for i in range(num_clients)}

    # Ensure each node has required degree
    for node in range(num_clients):
        current_neighbors = graph[node]
        needed = neighbors_per_client - len(current_neighbors)
        if needed <= 0:
            continue
        # collect candidate nodes (not self, not already neighbor, not exceeding their max)
        candidates = []
        for cand in range(num_clients):
            if cand != node and cand not in current_neighbors and len(graph[cand]) < neighbors_per_client:
                candidates.append(cand)
        random.shuffle(candidates)
        for cand in candidates[:needed]:
            graph[node].add(cand)
            graph[cand].add(node)

    # Convert sets to lists
    return {i: list(graph[i]) for i in range(num_clients)}