from __future__ import annotations


def welsh_powell(adj: list[list[int]], k: int) -> list[int] | None:
    """Welsh-Powell graph coloring.

    Args:
        adj: adjacency list of an undirected graph
        k: maximum allowed number of colors

    Returns:
        A valid coloring if the number of colors used is <= k.
        Otherwise, return None.

    Algorithm:
        1. Sort vertices by degree, largest first (ties by vertex ID).
        2. Take the next color. Sweep the sorted list and give that color to
        every uncolored vertex that has no neighbor already in this color.
        3. Repeat with a new color until every vertex is colored.
    """
    n = len(adj)

    if n == 0:
        return []

    if k <= 0:
        return None

    # A graph with a self-loop cannot be properly colored.
    if any(v in adj[v] for v in range(n)):
        return None

    # Highest degree first; break ties by vertex ID.
    order = sorted(range(n), key=lambda v: (-len(adj[v]), v))

    # -1 means the vertex has not been colored.
    colors = [-1] * n
    uncolored = order

    c = 0
    while uncolored:
        # More than k colors would be needed: give up.
        if c >= k:
            return None

        # Vertices that are adjacent to something already colored c.
        blocked = set()
        remaining = []

        for v in uncolored:
            if v in blocked:
                remaining.append(v)
            else:
                colors[v] = c
                blocked.update(adj[v])

        uncolored = remaining
        c += 1

    return colors
