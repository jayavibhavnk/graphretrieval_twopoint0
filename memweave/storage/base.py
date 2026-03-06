"""Abstract storage interface for MemWeave."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from memweave.core.types import MemoryNode, MemoryEdge


class BaseStore(ABC):
    """Interface for persistence backends."""

    @abstractmethod
    def save_node(self, node: MemoryNode) -> None: ...

    @abstractmethod
    def load_node(self, node_id: str) -> MemoryNode | None: ...

    @abstractmethod
    def delete_node(self, node_id: str) -> bool: ...

    @abstractmethod
    def list_nodes(
        self,
        agent_id: str | None = None,
        scope: str | None = None,
        tier: str | None = None,
        limit: int = 1000,
    ) -> list[MemoryNode]: ...

    @abstractmethod
    def save_edge(self, edge: MemoryEdge) -> None: ...

    @abstractmethod
    def load_edges(self, node_id: str, direction: str = "out") -> list[MemoryEdge]: ...

    @abstractmethod
    def save_metadata(self, key: str, value: Any) -> None: ...

    @abstractmethod
    def load_metadata(self, key: str) -> Any: ...

    @abstractmethod
    def clear(self) -> None: ...
