"""Backtracking: exact graph k-coloring.

Returns a valid coloring, or None when NO k-coloring exists (a proof, not "gave up").
Two additions to plain backtracking:
  1. BFS vertex order: every vertex (except each component's start) already has a colored
     neighbor when its turn comes, so a wrong choice is detected right away.
  2. Color symmetry pruning: a vertex may reuse an old color or open ONE new color,
     so colorings that differ only by renaming colors are searched once, not k! times.
"""
from collections import deque


def _bfs_order(adj):
    """Vertices in BFS order, starting from the highest-degree vertex of each component."""
    n = len(adj)
    seen = [False] * n
    order = []
    for s in sorted(range(n), key=lambda v: -len(adj[v])):   # high degree first
        if seen[s]:
            continue                                         # already reached from an earlier start
        seen[s] = True
        q = deque([s])
        while q:
            v = q.popleft()
            order.append(v)
            for u in sorted(adj[v], key=lambda u: -len(adj[u])):
                if not seen[u]:
                    seen[u] = True
                    q.append(u)
    return order


def backtrack(adj, k):
    n = len(adj)
    if n == 0:
        return []
    if k <= 0:
        return None
    order = _bfs_order(adj)
    colors = [-1] * n                                        # -1 = not colored yet

    def go(i, used):
        """order[:i] is colored with colors 0..used-1. Can the rest be colored?"""
        if i == n:
            return True
        v = order[i]
        nb_colors = {colors[u] for u in adj[v]}              # colors taken by v's neighbors
        for c in range(min(used + 1, k)):                    # old colors + at most one new color
            if c in nb_colors:
                continue
            colors[v] = c
            if go(i + 1, max(used, c + 1)):
                return True
        colors[v] = -1                                       # undo before going back
        return False

    return colors if go(0, 0) else None
