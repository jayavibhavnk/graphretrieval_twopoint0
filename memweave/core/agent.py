"""
AgentMemory — per-agent memory interface.

Each agent gets its own memory context backed by a shared MemoryGraph.
The agent can add, recall, forget, and share memories while the graph
handles cross-agent connections behind the scenes.

This is the Letta-style "memory block" concept taken further: instead
of flat key-value blocks, each agent's memory is a subgraph with
typed edges, tiered storage, and scoped visibility.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

from memweave.core.types import (
    AccessLevel,
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryScope,
    MemoryTier,
    MemoryType,
    RetrievalResult,
)
from memweave.core.graph import MemoryGraph
from memweave.core.consolidation import ConsolidationEngine, ConsolidationResult
from memweave.extraction.extractor import LocalExtractor, create_extractor


class AgentMemory:
    """
    A single agent's view into the memory fabric.

    Provides a clean API for:
    - Adding memories (from text, conversations, or raw nodes)
    - Recalling memories (vector, graph, hybrid, multigraph)
    - Managing working memory (context window)
    - Sharing and subscribing to other agents' memories
    - Running consolidation cycles
    """

    def __init__(
        self,
        agent_id: str,
        graph: MemoryGraph,
        consolidation: ConsolidationEngine | None = None,
        extractor: LocalExtractor | None = None,
        default_scope: MemoryScope = MemoryScope.PRIVATE,
        working_capacity: int = 20,
    ):
        self.agent_id = agent_id
        self._graph = graph
        self._consolidation = consolidation or ConsolidationEngine()
        self._extractor = extractor or LocalExtractor()
        self._default_scope = default_scope
        self._working_capacity = working_capacity
        self._working_memory: list[str] = []
        self._persona: dict[str, Any] = {}
        self._subscriptions: list[str] = []

    @property
    def graph(self) -> MemoryGraph:
        return self._graph

    @property
    def working_memory(self) -> list[MemoryNode]:
        """Current working memory (most immediately relevant memories)."""
        return [
            self._graph.get_node(nid) for nid in self._working_memory
            if self._graph.has_node(nid)
        ]

    @property
    def working_memory_text(self) -> str:
        """Working memory formatted as a text block for LLM context injection."""
        nodes = self.working_memory
        if not nodes:
            return ""
        lines = [f"[Memory {i+1}] {n.content}" for i, n in enumerate(nodes) if n]
        return "\n".join(lines)

    # ── Persona (Letta-style agent self-concept) ─────────────────────

    def set_persona(self, **kwargs) -> None:
        """Set agent persona attributes (name, role, personality, etc.)."""
        self._persona.update(kwargs)
        content = "; ".join(f"{k}: {v}" for k, v in self._persona.items())
        existing = [
            n for n in self._graph.nodes()
            if n.agent_id == self.agent_id and n.metadata.get("_persona")
        ]
        if existing:
            self._graph.update_node(existing[0].id, content=content)
        else:
            node = MemoryNode(
                content=content,
                memory_type=MemoryType.SEMANTIC,
                tier=MemoryTier.LONG_TERM,
                scope=MemoryScope.PRIVATE,
                agent_id=self.agent_id,
                importance=1.0,
                decay_rate=0.0,
                metadata={"_persona": True},
            )
            self._graph.add_node(node)

    def get_persona(self) -> dict[str, Any]:
        return self._persona.copy()

    # ── Core memory operations ───────────────────────────────────────

    def add(
        self,
        content: str,
        *,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        scope: MemoryScope | None = None,
        importance: float = 0.5,
        entities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        tier: MemoryTier = MemoryTier.SHORT_TERM,
        auto_extract: bool = False,
    ) -> str | list[str]:
        """
        Add a memory. Returns the node ID (or list of IDs if auto_extract
        produces multiple memories).
        """
        scope = scope or self._default_scope

        if auto_extract:
            result = self._extractor.extract_from_text(content, self.agent_id, scope)
            ids = []
            for mem in result.memories:
                mem.scope = scope
                nid = self._graph.add_node(mem)
                ids.append(nid)
            if not ids:
                return self._add_single(content, memory_type, scope, importance, entities, metadata, tier)
            return ids

        return self._add_single(content, memory_type, scope, importance, entities, metadata, tier)

    def _add_single(
        self,
        content: str,
        memory_type: MemoryType,
        scope: MemoryScope,
        importance: float,
        entities: list[str] | None,
        metadata: dict[str, Any] | None,
        tier: MemoryTier,
    ) -> str:
        node = MemoryNode(
            content=content,
            memory_type=memory_type,
            tier=tier,
            scope=scope,
            agent_id=self.agent_id,
            importance=importance,
            entities=entities or [],
            metadata=metadata or {},
        )
        nid = self._graph.add_node(node)

        if tier == MemoryTier.WORKING:
            self._working_memory.append(nid)
            if len(self._working_memory) > self._working_capacity:
                evicted = self._working_memory.pop(0)
                evicted_node = self._graph.get_node(evicted)
                if evicted_node:
                    evicted_node.tier = MemoryTier.SHORT_TERM

        return nid

    def add_conversation(
        self,
        messages: list[dict[str, str]],
        scope: MemoryScope | None = None,
    ) -> list[str]:
        """Extract and store memories from a conversation."""
        scope = scope or self._default_scope
        result = self._extractor.extract_from_conversation(messages, self.agent_id, scope)
        ids = []
        for mem in result.memories:
            nid = self._graph.add_node(mem)
            ids.append(nid)
        return ids

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Manually add a typed edge between two memories."""
        self._graph.add_edge(MemoryEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            weight=weight,
            metadata=metadata or {},
        ))

    # ── Retrieval ────────────────────────────────────────────────────

    def recall(
        self,
        query: str,
        k: int = 10,
        strategy: str = "hybrid",
        scope: MemoryScope | None = None,
        include_shared: bool = True,
        edge_types: set[EdgeType] | None = None,
    ) -> list[RetrievalResult]:
        """
        Recall memories relevant to a query.

        Strategies: "vector", "graph", "hybrid", "multigraph"
        """
        scope_filter = scope if not include_shared else None
        agent_filter = None if include_shared else self.agent_id

        results = self._graph.retrieve(
            query,
            k=k,
            strategy=strategy,
            scope_filter=scope_filter,
            agent_filter=agent_filter,
            edge_types=edge_types,
        )
        return results

    def recall_context(
        self,
        query: str,
        k: int = 5,
        strategy: str = "hybrid",
    ) -> str:
        """Recall memories and format them as an LLM-injectable context string."""
        results = self.recall(query, k=k, strategy=strategy)
        if not results:
            return ""
        lines = []
        for i, r in enumerate(results):
            lines.append(f"[Memory {i+1}, relevance={r.score:.2f}] {r.node.content}")
        return "\n".join(lines)

    def get_related(
        self,
        memory_id: str,
        depth: int = 2,
        edge_types: set[EdgeType] | None = None,
    ) -> list[MemoryNode]:
        """Get memories related to a specific memory via graph traversal."""
        subgraph = self._graph.get_subgraph(memory_id, depth=depth, edge_types=edge_types)
        nodes = []
        for nid in subgraph:
            node = self._graph.get_node(nid)
            if node and nid != memory_id:
                nodes.append(node)
        return nodes

    # ── Memory management ────────────────────────────────────────────

    def forget(self, memory_id: str) -> bool:
        """Remove a specific memory."""
        if memory_id in self._working_memory:
            self._working_memory.remove(memory_id)
        return self._graph.remove_node(memory_id)

    def pin(self, memory_id: str) -> bool:
        """Pin a memory to working memory (prevents eviction)."""
        node = self._graph.get_node(memory_id)
        if node is None:
            return False
        node.tier = MemoryTier.WORKING
        node.importance = max(node.importance, 0.9)
        node.decay_rate = 0.0
        if memory_id not in self._working_memory:
            self._working_memory.append(memory_id)
        return True

    def unpin(self, memory_id: str) -> bool:
        node = self._graph.get_node(memory_id)
        if node is None:
            return False
        node.tier = MemoryTier.SHORT_TERM
        node.decay_rate = 0.01
        if memory_id in self._working_memory:
            self._working_memory.remove(memory_id)
        return True

    def promote(self, memory_id: str, scope: MemoryScope) -> bool:
        """Promote a memory to a wider scope (e.g., private → team)."""
        node = self._graph.get_node(memory_id)
        if node is None or node.agent_id != self.agent_id:
            return False
        node.scope = scope
        return True

    def consolidate(self) -> ConsolidationResult:
        """Run a consolidation cycle on this agent's memories."""
        return self._consolidation.consolidate(self._graph)

    # ── Working memory management ────────────────────────────────────

    def load_to_working(self, query: str, k: int = 5) -> list[str]:
        """Load the top-k most relevant memories into working memory."""
        results = self.recall(query, k=k)
        loaded = []
        for r in results:
            if r.node.id not in self._working_memory:
                r.node.tier = MemoryTier.WORKING
                self._working_memory.append(r.node.id)
                loaded.append(r.node.id)
        while len(self._working_memory) > self._working_capacity:
            evicted = self._working_memory.pop(0)
            evicted_node = self._graph.get_node(evicted)
            if evicted_node:
                evicted_node.tier = MemoryTier.SHORT_TERM
        return loaded

    def clear_working(self) -> None:
        for nid in self._working_memory:
            node = self._graph.get_node(nid)
            if node:
                node.tier = MemoryTier.SHORT_TERM
        self._working_memory.clear()

    # ── Stats ────────────────────────────────────────────────────────

    def stats(self) -> dict:
        my_nodes = [n for n in self._graph.nodes() if n.agent_id == self.agent_id]
        tier_counts = {}
        type_counts = {}
        for n in my_nodes:
            tier_counts[n.tier.name] = tier_counts.get(n.tier.name, 0) + 1
            type_counts[n.memory_type.name] = type_counts.get(n.memory_type.name, 0) + 1

        return {
            "agent_id": self.agent_id,
            "total_memories": len(my_nodes),
            "working_memory_size": len(self._working_memory),
            "by_tier": tier_counts,
            "by_type": type_counts,
            "graph_stats": self._graph.stats(),
        }
