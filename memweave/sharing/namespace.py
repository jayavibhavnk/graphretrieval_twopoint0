"""
Memory namespaces for isolation and selective sharing.

Namespaces provide logical partitioning of the memory space:
- Each agent has a PRIVATE namespace (default)
- Teams share a TEAM namespace
- A GLOBAL namespace is readable by all agents

This is the "two-tier memory" from "Collaborative Memory" (arXiv:2505.18279),
extended with namespace-level subscriptions for reactive memory sharing.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from memweave.core.types import MemoryNode, MemoryScope


@dataclass
class MemoryEvent:
    """Event emitted when a memory changes within a namespace."""
    event_type: str  # "add", "update", "remove", "promote"
    node: MemoryNode
    namespace: str
    timestamp: float = field(default_factory=time.time)


SubscriptionCallback = Callable[[MemoryEvent], None]


class NamespaceManager:
    """
    Manages memory namespaces and cross-namespace subscriptions.

    Agents can:
    - Write to their private namespace
    - Publish memories to team/global namespaces
    - Subscribe to events in other namespaces
    - Project memories with role-specific views
    """

    def __init__(self):
        self._namespaces: dict[str, set[str]] = defaultdict(set)
        self._subscriptions: dict[str, list[tuple[str, SubscriptionCallback, dict | None]]] = defaultdict(list)
        self._event_log: list[MemoryEvent] = []

    def _namespace_key(self, scope: MemoryScope, owner: str = "") -> str:
        if scope == MemoryScope.PRIVATE:
            return f"private:{owner}"
        elif scope == MemoryScope.TEAM:
            return f"team:{owner}"
        else:
            return "global"

    def add_to_namespace(
        self,
        node: MemoryNode,
        scope: MemoryScope,
        owner: str = "",
    ) -> None:
        key = self._namespace_key(scope, owner)
        self._namespaces[key].add(node.id)

        event = MemoryEvent(
            event_type="add",
            node=node,
            namespace=key,
        )
        self._event_log.append(event)
        self._notify(key, event)

    def remove_from_namespace(
        self,
        node_id: str,
        scope: MemoryScope,
        owner: str = "",
    ) -> None:
        key = self._namespace_key(scope, owner)
        self._namespaces[key].discard(node_id)

    def get_namespace_ids(
        self,
        scope: MemoryScope,
        owner: str = "",
    ) -> set[str]:
        key = self._namespace_key(scope, owner)
        return self._namespaces.get(key, set()).copy()

    def promote(
        self,
        node: MemoryNode,
        from_scope: MemoryScope,
        to_scope: MemoryScope,
        owner: str = "",
    ) -> None:
        """Move a memory from one namespace to another (e.g., private → team)."""
        from_key = self._namespace_key(from_scope, owner)
        to_key = self._namespace_key(to_scope, owner)
        self._namespaces[from_key].discard(node.id)
        self._namespaces[to_key].add(node.id)
        node.scope = to_scope

        event = MemoryEvent(
            event_type="promote",
            node=node,
            namespace=to_key,
        )
        self._event_log.append(event)
        self._notify(to_key, event)

    # ── Subscriptions ────────────────────────────────────────────────

    def subscribe(
        self,
        agent_id: str,
        namespace_key: str,
        callback: SubscriptionCallback,
        event_filter: dict | None = None,
    ) -> None:
        """
        Subscribe an agent to events in a namespace.

        event_filter can include:
        - "event_types": list of event types to listen for
        - "memory_types": list of MemoryType names to filter
        - "min_importance": minimum importance threshold
        """
        self._subscriptions[namespace_key].append((agent_id, callback, event_filter))

    def unsubscribe(self, agent_id: str, namespace_key: str) -> int:
        before = len(self._subscriptions.get(namespace_key, []))
        self._subscriptions[namespace_key] = [
            (aid, cb, f) for aid, cb, f in self._subscriptions.get(namespace_key, [])
            if aid != agent_id
        ]
        return before - len(self._subscriptions.get(namespace_key, []))

    def _notify(self, namespace_key: str, event: MemoryEvent) -> None:
        for agent_id, callback, event_filter in self._subscriptions.get(namespace_key, []):
            if self._matches_filter(event, event_filter):
                try:
                    callback(event)
                except Exception:
                    pass

    @staticmethod
    def _matches_filter(event: MemoryEvent, filt: dict | None) -> bool:
        if filt is None:
            return True
        if "event_types" in filt and event.event_type not in filt["event_types"]:
            return False
        if "memory_types" in filt and event.node.memory_type.name not in filt["memory_types"]:
            return False
        if "min_importance" in filt and event.node.importance < filt["min_importance"]:
            return False
        return True

    def get_event_log(self, namespace_key: str | None = None, limit: int = 100) -> list[MemoryEvent]:
        events = self._event_log
        if namespace_key:
            events = [e for e in events if e.namespace == namespace_key]
        return events[-limit:]
