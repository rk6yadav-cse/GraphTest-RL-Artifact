from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from .models import JsonDict


@dataclass(frozen=True)
class Graph:
    nodes: dict[str, JsonDict]
    edges: list[JsonDict]


def build_graph(state: JsonDict) -> Graph:
    nodes = {obj["id"]: dict(obj) for obj in state.get("objects", []) if "id" in obj}
    edges = [dict(edge) for edge in state.get("relations", [])]
    return Graph(nodes=nodes, edges=edges)


def serialize_graph(graph: Graph, limit: int = 18) -> str:
    ranked = sorted(graph.nodes.values(), key=lambda node: node_relevance(node, graph), reverse=True)
    lines = ["Objects:"]
    for node in ranked[:limit]:
        attrs = []
        for key in ("type", "row", "col", "value", "state", "visible"):
            if key in node:
                attrs.append(f"{key}={node[key]}")
        lines.append(f"- {node['id']}: " + ", ".join(attrs))
    lines.append("Relations:")
    for edge in graph.edges[:limit * 2]:
        lines.append(f"- {edge.get('source')} {edge.get('relation')} {edge.get('target')}")
    return "\n".join(lines)


def node_relevance(node: JsonDict, graph: Graph) -> float:
    score = 0.0
    kind = node.get("type")
    if kind in {"key", "door", "goal", "obstacle", "control"}:
        score += 5.0
    if kind in {"tile", "gem"}:
        score += 1.0
    if node.get("state") in {"locked", "available", "outside_board", "invalid"}:
        score += 3.0
    if node.get("clickable"):
        score += 1.0
    for edge in graph.edges:
        if edge.get("source") == node.get("id") or edge.get("target") == node.get("id"):
            if edge.get("relation") in {"unlocks", "blocks", "mergeable_with", "same_symbol_as"}:
                score += 2.0
            if edge.get("relation") == "adjacent_to":
                score += 0.5
    return score


def shortest_grid_path(
    start: tuple[int, int],
    target: tuple[int, int],
    width: int,
    height: int,
    blocked: set[tuple[int, int]],
) -> list[str]:
    moves = [
        ("ArrowUp", (-1, 0)),
        ("ArrowDown", (1, 0)),
        ("ArrowLeft", (0, -1)),
        ("ArrowRight", (0, 1)),
    ]
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        current, path = queue.popleft()
        if current == target:
            return path
        for key, (dr, dc) in moves:
            nxt = (current[0] + dr, current[1] + dc)
            if nxt in seen or nxt in blocked:
                continue
            if nxt[0] < 0 or nxt[0] >= height or nxt[1] < 0 or nxt[1] >= width:
                continue
            seen.add(nxt)
            queue.append((nxt, path + [key]))
    return []
