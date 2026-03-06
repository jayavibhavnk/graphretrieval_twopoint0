"""
MemoryFabric — the top-level orchestrator.

The fabric manages:
- Multiple agents' memories in a shared graph
- Cross-agent access control and sharing
- Namespace isolation and subscription
- Global consolidation and maintenance
- Plugin registration

Think of it as the "operating system" for agent memory, providing
virtual memory management across a mesh of cooperating agents.
"""

from __future__ import annotations

import time
from typing import Any, Callable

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
from memweave.core.config import MemWeaveConfig
from memweave.core.graph import MemoryGraph
from memweave.core.agent import AgentMemory
from memweave.core.consolidation import ConsolidationEngine, ConsolidationResult
from memweave.core.embeddings import create_embedding_backend
from memweave.sharing.access_control import AccessControl
from memweave.sharing.namespace import NamespaceManager, MemoryEvent
from memweave.extraction.extractor import create_extractor


class MemoryFabric:
    """
    Top-level API for MemWeave — manages the entire agent memory mesh.

    Usage:
        fabric = MemoryFabric()
        alice = fabric.create_agent("alice")
        bob = fabric.create_agent("bob")

        alice.add("The project uses Python 3.12")
        alice.promote(mem_id, MemoryScope.TEAM)

        fabric.grant_access("bob", "alice", AccessLevel.READ)
        results = bob.recall("What language does the project use?")
    """

    def __init__(self, config: MemWeaveConfig | None = None):
        self.config = config or MemWeaveConfig()
        self._embedding = create_embedding_backend(
            self.config.embedding_backend,
            dim=self.config.embedding_dim,
        )
        self._graph = MemoryGraph(embedding=self._embedding)
        self._agents: dict[str, AgentMemory] = {}
        self._access_control = AccessControl()
        self._namespace_manager = NamespaceManager()
        self._consolidation = ConsolidationEngine(
            stm_to_ltm_threshold=self.config.stm_to_ltm_threshold,
            ltm_to_archival_age=self.config.ltm_to_archival_age,
            merge_threshold=self.config.similarity_merge_threshold,
            working_capacity=self.config.working_memory_capacity,
            stm_capacity=self.config.short_term_capacity,
        )
        self._extractor = create_extractor(
            self.config.extraction_backend,
            **({"model": self.config.extraction_model} if self.config.extraction_backend == "openai" else {}),
        )
        self._plugins: dict[str, Any] = {}
        self._created_at = time.time()

    # ── Agent management ─────────────────────────────────────────────

    def create_agent(
        self,
        agent_id: str,
        *,
        default_scope: MemoryScope = MemoryScope.PRIVATE,
        persona: dict[str, Any] | None = None,
    ) -> AgentMemory:
        """Create a new agent with its own memory context."""
        if agent_id in self._agents:
            return self._agents[agent_id]

        agent = AgentMemory(
            agent_id=agent_id,
            graph=self._graph,
            consolidation=self._consolidation,
            extractor=self._extractor,
            default_scope=default_scope,
            working_capacity=self.config.working_memory_capacity,
        )

        if persona:
            agent.set_persona(**persona)

        self._agents[agent_id] = agent
        return agent

    def get_agent(self, agent_id: str) -> AgentMemory | None:
        return self._agents.get(agent_id)

    def list_agents(self) -> list[str]:
        return list(self._agents.keys())

    def remove_agent(self, agent_id: str) -> bool:
        if agent_id not in self._agents:
            return False
        for node in list(self._graph.nodes()):
            if node.agent_id == agent_id:
                self._graph.remove_node(node.id)
        del self._agents[agent_id]
        return True

    # ── Cross-agent access control ───────────────────────────────────

    def grant_access(
        self,
        agent_id: str,
        target_agent_id: str,
        level: AccessLevel = AccessLevel.READ,
        ttl: float | None = None,
    ) -> None:
        """Grant agent_id access to target_agent_id's memories."""
        self._access_control.grant(
            agent_id, target_agent_id, level=level, ttl=ttl,
        )

    def revoke_access(self, agent_id: str, target_agent_id: str) -> int:
        return self._access_control.revoke(agent_id, target_agent_id)

    def check_access(
        self,
        agent_id: str,
        target_agent_id: str,
        level: AccessLevel = AccessLevel.READ,
    ) -> bool:
        return self._access_control.check(agent_id, target_agent_id, level)

    # ── Team management ──────────────────────────────────────────────

    def create_team(
        self,
        team_id: str,
        members: list[str],
        mutual_access: AccessLevel = AccessLevel.READ,
    ) -> None:
        """Create a team with mutual memory access."""
        self._access_control.create_team(team_id, members)
        if mutual_access != AccessLevel.NONE:
            self._access_control.grant_team(team_id, mutual_access)

    def add_to_team(self, team_id: str, agent_id: str) -> None:
        self._access_control.add_to_team(team_id, agent_id)

    # ── Cross-agent retrieval ────────────────────────────────────────

    def query_across_agents(
        self,
        query: str,
        requesting_agent: str,
        k: int = 10,
        strategy: str = "hybrid",
    ) -> list[RetrievalResult]:
        """
        Query memories across all agents that the requesting agent can access.

        Respects access control — only returns memories from agents that
        have granted access to the requesting agent.
        """
        accessible = self._access_control.get_accessible_agents(requesting_agent)
        results = self._graph.retrieve(
            query,
            k=k,
            strategy=strategy,
        )
        filtered = []
        for r in results:
            if r.node.agent_id in accessible:
                filtered.append(r)
            elif r.node.scope == MemoryScope.GLOBAL:
                filtered.append(r)
            elif r.node.scope == MemoryScope.TEAM:
                if self._access_control.check(requesting_agent, r.node.agent_id):
                    filtered.append(r)
        return filtered[:k]

    # ── Memory sharing ───────────────────────────────────────────────

    def share_memory(
        self,
        source_agent: str,
        target_agent: str,
        memory_id: str,
    ) -> bool:
        """Share a specific memory from one agent to another."""
        node = self._graph.get_node(memory_id)
        if node is None or node.agent_id != source_agent:
            return False
        if not self._access_control.check(target_agent, source_agent, AccessLevel.READ):
            self.grant_access(target_agent, source_agent, AccessLevel.READ)
        node.scope = MemoryScope.TEAM
        return True

    def broadcast_memory(
        self,
        agent_id: str,
        content: str,
        importance: float = 0.5,
    ) -> str:
        """Create a memory visible to all agents."""
        node = MemoryNode(
            content=content,
            memory_type=MemoryType.SEMANTIC,
            tier=MemoryTier.LONG_TERM,
            scope=MemoryScope.GLOBAL,
            agent_id=agent_id,
            importance=importance,
        )
        return self._graph.add_node(node)

    # ── Cross-agent linking ──────────────────────────────────────────

    def link_memories(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType = EdgeType.ASSOCIATIVE,
        weight: float = 1.0,
        bidirectional: bool = False,
    ) -> None:
        """Create an explicit edge between any two memories (even across agents)."""
        self._graph.add_edge(MemoryEdge(
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            weight=weight,
        ))
        if bidirectional:
            self._graph.add_edge(MemoryEdge(
                source_id=target_id,
                target_id=source_id,
                edge_type=edge_type,
                weight=weight,
            ))

    # ── Namespace subscriptions ──────────────────────────────────────

    def subscribe(
        self,
        agent_id: str,
        source_agent_id: str,
        callback: Callable[[MemoryEvent], None],
        event_filter: dict | None = None,
    ) -> None:
        """Subscribe an agent to another agent's memory events."""
        namespace_key = f"private:{source_agent_id}"
        self._namespace_manager.subscribe(agent_id, namespace_key, callback, event_filter)

    # ── Global consolidation ─────────────────────────────────────────

    def consolidate_all(self) -> ConsolidationResult:
        """Run consolidation across the entire memory graph."""
        return self._consolidation.consolidate(self._graph)

    # ── Plugin system ────────────────────────────────────────────────

    def register_plugin(self, name: str, plugin: Any) -> None:
        """Register a plugin (custom retrieval strategy, storage backend, etc.)."""
        self._plugins[name] = plugin
        if hasattr(plugin, "on_register"):
            plugin.on_register(self)

    def get_plugin(self, name: str) -> Any:
        return self._plugins.get(name)

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, path: str | None = None) -> None:
        """Save the entire fabric state to SQLite."""
        from memweave.storage.sqlite_store import SQLiteStore
        store = SQLiteStore(path or self.config.sqlite_path)
        for node in self._graph.nodes():
            store.save_node(node)
        for node in self._graph.nodes():
            for edge in self._graph.get_edges(node.id, direction="out"):
                store.save_edge(edge)
        store.save_metadata("agents", self.list_agents())
        store.save_metadata("config", {
            "embedding_backend": self.config.embedding_backend,
            "embedding_dim": self.config.embedding_dim,
        })
        store.close()

    @classmethod
    def load(cls, path: str) -> MemoryFabric:
        """Load a fabric from a SQLite database."""
        from memweave.storage.sqlite_store import SQLiteStore
        store = SQLiteStore(path)
        config_data = store.load_metadata("config") or {}
        config = MemWeaveConfig(
            embedding_backend=config_data.get("embedding_backend", "local"),
            embedding_dim=config_data.get("embedding_dim", 384),
            sqlite_path=path,
        )
        fabric = cls(config=config)

        nodes = store.list_nodes(limit=100_000)
        for node in nodes:
            fabric._graph.add_node(node, auto_link=False)

        for node in nodes:
            edges = store.load_edges(node.id, direction="out")
            for edge in edges:
                fabric._graph.add_edge(edge)

        agent_ids = store.load_metadata("agents") or []
        for agent_id in agent_ids:
            fabric.create_agent(agent_id)

        store.close()
        return fabric

    # ── Stats ────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "agents": len(self._agents),
            "agent_ids": self.list_agents(),
            "graph": self._graph.stats(),
            "access_control": self._access_control.stats(),
            "uptime_seconds": time.time() - self._created_at,
        }

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"MemoryFabric(agents={s['agents']}, "
            f"nodes={s['graph']['nodes']}, "
            f"edges={s['graph']['total_edges']})"
        )
