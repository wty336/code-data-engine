"""Graph traversal helpers used by the dependency resolution playground."""
from collections import deque
from collections.abc import Iterable, Iterator


def breadth_first_layers(
    start: str,
    edges: dict[str, Iterable[str]],
) -> Iterator[list[str]]:
    """Yield BFS layers starting from ``start``.

    Nodes inside one layer share the same shortest path distance from
    ``start``. The walk tolerates cycles because every node is visited once.
    """
    if not isinstance(start, str) or not start:
        raise ValueError("start must be a non-empty string")
    seen = {start}
    frontier = deque([[start]])
    while frontier:
        layer = frontier.popleft()
        yield layer
        next_layer = []
        for node in layer:
            for neighbour in edges.get(node, ()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    next_layer.append(neighbour)
        if next_layer:
            frontier.append(next_layer)


def shortest_distance(
    start: str,
    goal: str,
    edges: dict[str, Iterable[str]],
) -> int:
    """Return the number of edges on the shortest path, or -1 when unreachable."""
    for depth, layer in enumerate(breadth_first_layers(start, edges)):
        if goal in layer:
            return depth
    return -1
