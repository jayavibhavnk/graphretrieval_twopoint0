"""
Memory consolidation engine — the "sleep cycle" for agent memory.

Inspired by Letta's tiered memory and human memory consolidation:
1. Working → Short-term: immediate capture
2. Short-term → Long-term: importance-based promotion
3. Long-term → Archival: age-based demotion
4. Duplicate merging: near-identical memories get fused
5. Decay: unused memories fade over time

This runs periodically (or on-demand) to keep the memory graph
healthy, compact, and relevant.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from memweave.core.types import MemoryNode, MemoryTier


@dataclass
class ConsolidationResult:
    promoted: int = 0
    demoted: int = 0
    merged: int = 0
    pruned: int = 0
    decayed: int = 0


class ConsolidationEngine:
    """
    Manages the lifecycle of memories across tiers.

    The consolidation cycle:
    1. Promote important STM → LTM
    2. Demote old LTM → Archival
    3. Merge near-duplicates
    4. Prune dead memories (importance ≈ 0)
    5. Apply decay to all memories
    """

    def __init__(
        self,
        stm_to_ltm_threshold: float = 0.4,
        ltm_to_archival_age: float = 86400.0 * 30,
        merge_threshold: float = 0.92,
        prune_threshold: float = 0.01,
        working_capacity: int = 20,
        stm_capacity: int = 200,
    ):
        self.stm_to_ltm_threshold = stm_to_ltm_threshold
        self.ltm_to_archival_age = ltm_to_archival_age
        self.merge_threshold = merge_threshold
        self.prune_threshold = prune_threshold
        self.working_capacity = working_capacity
        self.stm_capacity = stm_capacity
        self._last_consolidation = time.time()

    def consolidate(self, graph) -> ConsolidationResult:
        """Run a full consolidation cycle on the memory graph."""
        result = ConsolidationResult()

        result.promoted = self._promote_stm_to_ltm(graph)
        result.demoted = self._demote_ltm_to_archival(graph)
        result.merged = self._merge_duplicates(graph)
        result.decayed = graph.decay_all()
        result.pruned = self._prune_dead(graph)

        self._enforce_capacity(graph)
        self._last_consolidation = time.time()
        return result

    def _promote_stm_to_ltm(self, graph) -> int:
        promoted = 0
        for node in list(graph.nodes()):
            if node.tier == MemoryTier.SHORT_TERM:
                if node.effective_importance >= self.stm_to_ltm_threshold:
                    node.tier = MemoryTier.LONG_TERM
                    promoted += 1
        return promoted

    def _demote_ltm_to_archival(self, graph) -> int:
        demoted = 0
        now = time.time()
        for node in list(graph.nodes()):
            if node.tier == MemoryTier.LONG_TERM:
                if (now - node.last_accessed) > self.ltm_to_archival_age:
                    node.tier = MemoryTier.ARCHIVAL
                    node.decay_rate *= 0.5
                    demoted += 1
        return demoted

    def _merge_duplicates(self, graph) -> int:
        dupes = graph.find_duplicates(threshold=self.merge_threshold)
        merged = 0
        removed_ids: set[str] = set()
        for id_a, id_b, sim in dupes:
            if id_a in removed_ids or id_b in removed_ids:
                continue
            node_a = graph.get_node(id_a)
            node_b = graph.get_node(id_b)
            if node_a is None or node_b is None:
                continue
            if node_a.effective_importance >= node_b.effective_importance:
                keep, remove = id_a, id_b
            else:
                keep, remove = id_b, id_a
            if graph.merge_nodes(keep, remove):
                removed_ids.add(remove)
                merged += 1
        return merged

    def _prune_dead(self, graph) -> int:
        pruned = 0
        for node in list(graph.nodes()):
            if node.importance < self.prune_threshold and node.tier == MemoryTier.ARCHIVAL:
                graph.remove_node(node.id)
                pruned += 1
        return pruned

    def _enforce_capacity(self, graph) -> None:
        """Evict lowest-importance memories when tiers overflow."""
        tier_nodes: dict[MemoryTier, list[MemoryNode]] = {t: [] for t in MemoryTier}
        for node in graph.nodes():
            tier_nodes[node.tier].append(node)

        limits = {
            MemoryTier.WORKING: self.working_capacity,
            MemoryTier.SHORT_TERM: self.stm_capacity,
        }
        for tier, limit in limits.items():
            nodes = tier_nodes[tier]
            if len(nodes) > limit:
                nodes.sort(key=lambda n: n.effective_importance)
                excess = len(nodes) - limit
                for node in nodes[:excess]:
                    next_tier = {
                        MemoryTier.WORKING: MemoryTier.SHORT_TERM,
                        MemoryTier.SHORT_TERM: MemoryTier.LONG_TERM,
                    }.get(tier)
                    if next_tier:
                        node.tier = next_tier
