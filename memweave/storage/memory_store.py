"""In-memory storage backend — fast, ephemeral."""

from __future__ import annotations

from typing import Any

from memweave.core.types import MemoryNode, MemoryEdge, MemoryScope, MemoryTier
from memweave.storage.base import BaseStore


class InMemoryStore(BaseStore):
    """Dictionary-backed store for maximum speed. No persistence."""

    def __init__(self):
        self._nodes: dict[str, dict] = {}
        self._edges: list[dict] = []
        self._metadata: dict[str, Any] = {}

    def save_node(self, node: MemoryNode) -> None:
        self._nodes[node.id] = node.to_dict()

    def load_node(self, node_id: str) -> MemoryNode | None:
        d = self._nodes.get(node_id)
        return MemoryNode.from_dict(d) if d else None

    def delete_node(self, node_id: str) -> bool:
        if node_id in self._nodes:
            del self._nodes[node_id]
            self._edges = [e for e in self._edges
                           if e["source_id"] != node_id and e["target_id"] != node_id]
            return True
        return False

    def list_nodes(
        self,
        agent_id: str | None = None,
        scope: str | None = None,
        tier: str | None = None,
        limit: int = 1000,
    ) -> list[MemoryNode]:
        results = []
        for d in self._nodes.values():
            if agent_id and d.get("agent_id") != agent_id:
                continue
            if scope and d.get("scope") != scope:
                continue
            if tier and d.get("tier") != tier:
                continue
            results.append(MemoryNode.from_dict(d))
            if len(results) >= limit:
                break
        return results

    def save_edge(self, edge: MemoryEdge) -> None:
        self._edges.append(edge.to_dict())

    def load_edges(self, node_id: str, direction: str = "out") -> list[MemoryEdge]:
        results = []
        for d in self._edges:
            if direction in ("out", "both") and d["source_id"] == node_id:
                results.append(MemoryEdge(
                    source_id=d["source_id"],
                    target_id=d["target_id"],
                    edge_type=__import__("memweave.core.types", fromlist=["EdgeType"]).EdgeType[d["edge_type"]],
                    weight=d["weight"],
                    metadata=d.get("metadata", {}),
                ))
            if direction in ("in", "both") and d["target_id"] == node_id:
                results.append(MemoryEdge(
                    source_id=d["source_id"],
                    target_id=d["target_id"],
                    edge_type=__import__("memweave.core.types", fromlist=["EdgeType"]).EdgeType[d["edge_type"]],
                    weight=d["weight"],
                    metadata=d.get("metadata", {}),
                ))
        return results

    def save_metadata(self, key: str, value: Any) -> None:
        self._metadata[key] = value

    def load_metadata(self, key: str) -> Any:
        return self._metadata.get(key)

    def clear(self) -> None:
        self._nodes.clear()
        self._edges.clear()
        self._metadata.clear()
