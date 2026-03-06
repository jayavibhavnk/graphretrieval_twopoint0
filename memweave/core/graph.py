"""
MemoryGraph — multi-layer graph engine for MemWeave.

Inspired by MAGMA (arXiv:2601.03236), memory is represented across
orthogonal graph layers:

  - **Semantic layer**: similarity and topic relatedness
  - **Temporal layer**: chronological ordering and sequencing
  - **Causal layer**: cause-effect and dependency chains
  - **Entity layer**: shared entities and co-references

Each layer is a directed weighted graph (NetworkX DiGraph). Retrieval
is formulated as policy-guided traversal: the query determines which
layers to activate and how to fuse their results.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from typing import Callable, Iterator, Sequence

import networkx as nx
import numpy as np

from memweave.core.types import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryScope,
    MemoryTier,
    RetrievalResult,
)
from memweave.core.embeddings import BaseEmbedding, LocalEmbedding


class MemoryGraph:
    """
    Multi-layer graph holding all memory nodes and typed edges.

    Nodes are shared across layers; edges are layer-specific. This lets
    the same memory participate in semantic, temporal, causal, and entity
    relationships simultaneously with independent edge weights.
    """

    def __init__(self, embedding: BaseEmbedding | None = None):
        self._nodes: dict[str, MemoryNode] = {}
        self._layers: dict[EdgeType, nx.DiGraph] = {
            et: nx.DiGraph() for et in EdgeType
        }
        self._embedding = embedding or LocalEmbedding()
        self._embedding_matrix: np.ndarray | None = None
        self._embedding_ids: list[str] = []
        self._dirty_embeddings = True

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def embedding(self) -> BaseEmbedding:
        return self._embedding

    def nodes(self) -> Iterator[MemoryNode]:
        return iter(self._nodes.values())

    def get_node(self, node_id: str) -> MemoryNode | None:
        return self._nodes.get(node_id)

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    # ── Node operations ─────────────────────────────────────────────

    def add_node(self, node: MemoryNode, *, auto_link: bool = True) -> str:
        """
        Insert a memory node and optionally create automatic edges:
        - Semantic edges to the k most similar existing nodes
        - Temporal edge to the most recent prior node from the same agent
        - Entity edges to nodes sharing extracted entities
        """
        if node.embedding is None:
            node.embedding = self._embedding.embed(node.content)
            self._embedding.update_idf(node.content)

        self._nodes[node.id] = node
        for layer in self._layers.values():
            layer.add_node(node.id)
        self._dirty_embeddings = True

        if auto_link and self.node_count > 1:
            self._auto_link(node)

        return node.id

    def remove_node(self, node_id: str) -> bool:
        if node_id not in self._nodes:
            return False
        del self._nodes[node_id]
        for layer in self._layers.values():
            if layer.has_node(node_id):
                layer.remove_node(node_id)
        self._dirty_embeddings = True
        return True

    def update_node(self, node_id: str, **kwargs) -> bool:
        node = self._nodes.get(node_id)
        if node is None:
            return False
        for k, v in kwargs.items():
            if hasattr(node, k):
                setattr(node, k, v)
        if "content" in kwargs:
            node.embedding = self._embedding.embed(node.content)
            self._dirty_embeddings = True
        return True

    # ── Edge operations ──────────────────────────────────────────────

    def add_edge(self, edge: MemoryEdge) -> None:
        layer = self._layers[edge.edge_type]
        layer.add_edge(
            edge.source_id,
            edge.target_id,
            weight=edge.weight,
            edge_type=edge.edge_type.name,
            metadata=edge.metadata,
            created_at=edge.created_at,
        )

    def get_edges(
        self,
        node_id: str,
        edge_type: EdgeType | None = None,
        direction: str = "out",
    ) -> list[MemoryEdge]:
        """Get edges for a node, optionally filtered by type and direction."""
        results = []
        layers = [self._layers[edge_type]] if edge_type else self._layers.values()
        for et, layer in (
            [(edge_type, self._layers[edge_type])] if edge_type
            else self._layers.items()
        ):
            if not layer.has_node(node_id):
                continue
            if direction in ("out", "both"):
                for _, target, data in layer.out_edges(node_id, data=True):
                    results.append(MemoryEdge(
                        source_id=node_id,
                        target_id=target,
                        edge_type=et if isinstance(et, EdgeType) else EdgeType[data.get("edge_type", "ASSOCIATIVE")],
                        weight=data.get("weight", 1.0),
                        metadata=data.get("metadata", {}),
                    ))
            if direction in ("in", "both"):
                for source, _, data in layer.in_edges(node_id, data=True):
                    results.append(MemoryEdge(
                        source_id=source,
                        target_id=node_id,
                        edge_type=et if isinstance(et, EdgeType) else EdgeType[data.get("edge_type", "ASSOCIATIVE")],
                        weight=data.get("weight", 1.0),
                        metadata=data.get("metadata", {}),
                    ))
        return results

    # ── Automatic linking ────────────────────────────────────────────

    def _auto_link(self, node: MemoryNode, k_semantic: int = 5) -> None:
        """Create automatic edges when a new node is added."""
        self._link_semantic(node, k=k_semantic)
        self._link_temporal(node)
        self._link_entities(node)

    def _link_semantic(self, node: MemoryNode, k: int = 5) -> None:
        if node.embedding is None:
            return
        similar = self._find_similar_vectors(node.embedding, k + 1)
        for nid, score in similar:
            if nid == node.id:
                continue
            if score > 0.15:
                self.add_edge(MemoryEdge(
                    source_id=node.id,
                    target_id=nid,
                    edge_type=EdgeType.SEMANTIC,
                    weight=score,
                ))
                self.add_edge(MemoryEdge(
                    source_id=nid,
                    target_id=node.id,
                    edge_type=EdgeType.SEMANTIC,
                    weight=score,
                ))

    def _link_temporal(self, node: MemoryNode) -> None:
        """Link to the most recent prior node from the same agent."""
        best_id = None
        best_time = 0.0
        for nid, n in self._nodes.items():
            if nid == node.id:
                continue
            if n.agent_id == node.agent_id and n.created_at < node.created_at:
                if n.created_at > best_time:
                    best_time = n.created_at
                    best_id = nid
        if best_id:
            self.add_edge(MemoryEdge(
                source_id=best_id,
                target_id=node.id,
                edge_type=EdgeType.TEMPORAL,
                weight=1.0,
            ))

    def _link_entities(self, node: MemoryNode) -> None:
        """Link to nodes that share extracted entities."""
        if not node.entities:
            return
        node_entities = set(e.lower() for e in node.entities)
        for nid, n in self._nodes.items():
            if nid == node.id or not n.entities:
                continue
            overlap = node_entities & set(e.lower() for e in n.entities)
            if overlap:
                weight = len(overlap) / max(len(node_entities), len(n.entities))
                self.add_edge(MemoryEdge(
                    source_id=node.id,
                    target_id=nid,
                    edge_type=EdgeType.ENTITY,
                    weight=weight,
                ))

    # ── Vector similarity ────────────────────────────────────────────

    def _rebuild_embedding_matrix(self) -> None:
        ids = []
        vecs = []
        for nid, node in self._nodes.items():
            if node.embedding is not None:
                ids.append(nid)
                vecs.append(node.embedding)
        if vecs:
            self._embedding_matrix = np.array(vecs)
            self._embedding_ids = ids
        else:
            self._embedding_matrix = None
            self._embedding_ids = []
        self._dirty_embeddings = False

    def _find_similar_vectors(
        self, query_vec: np.ndarray, k: int = 10
    ) -> list[tuple[str, float]]:
        if self._dirty_embeddings:
            self._rebuild_embedding_matrix()
        if self._embedding_matrix is None or len(self._embedding_matrix) == 0:
            return []
        scores = BaseEmbedding.cosine_similarity_batch(query_vec, self._embedding_matrix)
        top_indices = np.argsort(scores)[::-1][:k]
        return [(self._embedding_ids[i], float(scores[i])) for i in top_indices]

    # ── Graph traversal ──────────────────────────────────────────────

    def bfs(
        self,
        start_id: str,
        edge_types: set[EdgeType] | None = None,
        max_depth: int = 3,
        max_nodes: int = 50,
    ) -> list[tuple[str, int]]:
        """Breadth-first search across specified graph layers."""
        if start_id not in self._nodes:
            return []
        edge_types = edge_types or set(EdgeType)
        visited: set[str] = set()
        queue: list[tuple[str, int]] = [(start_id, 0)]
        result: list[tuple[str, int]] = []

        while queue and len(result) < max_nodes:
            nid, depth = queue.pop(0)
            if nid in visited or depth > max_depth:
                continue
            visited.add(nid)
            result.append((nid, depth))
            for et in edge_types:
                layer = self._layers[et]
                if layer.has_node(nid):
                    for _, neighbor in layer.out_edges(nid):
                        if neighbor not in visited:
                            queue.append((neighbor, depth + 1))
        return result

    def astar(
        self,
        start_id: str,
        goal_embedding: np.ndarray,
        edge_types: set[EdgeType] | None = None,
        max_steps: int = 100,
    ) -> list[str]:
        """
        A* search through the memory graph toward a goal embedding.

        The heuristic is (1 - cosine_similarity) to the goal. This finds
        paths that move through the graph toward semantically relevant nodes.
        """
        if start_id not in self._nodes:
            return []
        edge_types = edge_types or set(EdgeType)

        def heuristic(nid: str) -> float:
            node = self._nodes.get(nid)
            if node is None or node.embedding is None:
                return 1.0
            return 1.0 - BaseEmbedding.cosine_similarity(node.embedding, goal_embedding)

        open_set: list[tuple[float, str]] = [(heuristic(start_id), start_id)]
        came_from: dict[str, str] = {}
        g_score: dict[str, float] = {start_id: 0.0}
        visited: set[str] = set()
        steps = 0

        while open_set and steps < max_steps:
            steps += 1
            _, current = heapq.heappop(open_set)
            if current in visited:
                continue
            visited.add(current)

            if heuristic(current) < 0.3:
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                return list(reversed(path))

            for et in edge_types:
                layer = self._layers[et]
                if not layer.has_node(current):
                    continue
                for _, neighbor, data in layer.out_edges(current, data=True):
                    if neighbor in visited:
                        continue
                    edge_weight = data.get("weight", 1.0)
                    tentative_g = g_score[current] + (1.0 / (edge_weight + 1e-6))
                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + heuristic(neighbor)
                        heapq.heappush(open_set, (f_score, neighbor))

        if visited:
            best = min(visited, key=heuristic)
            path = [best]
            current = best
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return list(reversed(path))
        return []

    def personalized_pagerank(
        self,
        seed_ids: list[str],
        edge_types: set[EdgeType] | None = None,
        alpha: float = 0.15,
        max_iter: int = 50,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """
        Personalized PageRank over specified graph layers.

        Ranks all nodes by their "importance" relative to the seed nodes,
        following multi-hop connections through selected edge types.
        """
        edge_types = edge_types or set(EdgeType)
        merged = nx.DiGraph()
        for et in edge_types:
            layer = self._layers[et]
            for u, v, data in layer.edges(data=True):
                if merged.has_edge(u, v):
                    merged[u][v]["weight"] += data.get("weight", 1.0)
                else:
                    merged.add_edge(u, v, weight=data.get("weight", 1.0))

        if merged.number_of_nodes() == 0:
            return []

        personalization = {nid: 0.0 for nid in merged.nodes()}
        for sid in seed_ids:
            if sid in personalization:
                personalization[sid] = 1.0 / len(seed_ids)

        try:
            pr = nx.pagerank(merged, alpha=alpha, personalization=personalization,
                             max_iter=max_iter, weight="weight")
        except (nx.PowerIterationFailedConvergence, ZeroDivisionError):
            pr = {nid: personalization.get(nid, 0.0) for nid in merged.nodes()}

        ranked = sorted(pr.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    # ── Multi-graph fusion retrieval ─────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: int = 10,
        strategy: str = "hybrid",
        scope_filter: MemoryScope | None = None,
        agent_filter: str | None = None,
        tier_filter: set[MemoryTier] | None = None,
        edge_types: set[EdgeType] | None = None,
        vector_weight: float = 0.5,
        graph_weight: float = 0.5,
    ) -> list[RetrievalResult]:
        """
        Retrieve memories using the specified strategy.

        Strategies:
        - "vector": pure embedding similarity
        - "graph": graph traversal from best vector matches
        - "hybrid": weighted fusion of vector + graph scores
        - "multigraph": MAGMA-style multi-layer traversal with fusion
        """
        query_embedding = self._embedding.embed(query)

        if strategy == "vector":
            return self._retrieve_vector(query_embedding, k, scope_filter, agent_filter, tier_filter)
        elif strategy == "graph":
            return self._retrieve_graph(query_embedding, k, edge_types, scope_filter, agent_filter, tier_filter)
        elif strategy == "multigraph":
            return self._retrieve_multigraph(query_embedding, k, scope_filter, agent_filter, tier_filter)
        else:
            return self._retrieve_hybrid(
                query_embedding, k, edge_types, scope_filter, agent_filter, tier_filter,
                vector_weight, graph_weight
            )

    def _apply_filters(
        self,
        node_id: str,
        scope_filter: MemoryScope | None,
        agent_filter: str | None,
        tier_filter: set[MemoryTier] | None,
    ) -> bool:
        node = self._nodes.get(node_id)
        if node is None:
            return False
        if scope_filter and node.scope != scope_filter:
            return False
        if agent_filter and node.agent_id != agent_filter:
            return False
        if tier_filter and node.tier not in tier_filter:
            return False
        return True

    def _retrieve_vector(
        self, query_vec: np.ndarray, k: int,
        scope_filter: MemoryScope | None, agent_filter: str | None,
        tier_filter: set[MemoryTier] | None,
    ) -> list[RetrievalResult]:
        similar = self._find_similar_vectors(query_vec, k * 3)
        results = []
        for nid, score in similar:
            if not self._apply_filters(nid, scope_filter, agent_filter, tier_filter):
                continue
            node = self._nodes[nid]
            node.touch()
            importance_boost = node.effective_importance * 0.1
            results.append(RetrievalResult(
                node=node, score=score + importance_boost, source_layer="vector"
            ))
            if len(results) >= k:
                break
        return sorted(results, key=lambda r: r.score, reverse=True)

    def _retrieve_graph(
        self, query_vec: np.ndarray, k: int,
        edge_types: set[EdgeType] | None,
        scope_filter: MemoryScope | None, agent_filter: str | None,
        tier_filter: set[MemoryTier] | None,
    ) -> list[RetrievalResult]:
        seeds = self._find_similar_vectors(query_vec, 3)
        if not seeds:
            return []

        score_map: dict[str, float] = {}
        path_map: dict[str, list[str]] = {}

        for seed_id, seed_score in seeds:
            path = self.astar(seed_id, query_vec, edge_types)
            for nid in path:
                if not self._apply_filters(nid, scope_filter, agent_filter, tier_filter):
                    continue
                node = self._nodes[nid]
                sim = BaseEmbedding.cosine_similarity(node.embedding, query_vec) if node.embedding is not None else 0.0
                graph_score = sim * 0.7 + node.effective_importance * 0.3
                if nid not in score_map or graph_score > score_map[nid]:
                    score_map[nid] = graph_score
                    path_map[nid] = path

        results = []
        for nid, score in sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:k]:
            node = self._nodes[nid]
            node.touch()
            results.append(RetrievalResult(
                node=node, score=score, source_layer="graph",
                path=path_map.get(nid, []),
            ))
        return results

    def _retrieve_hybrid(
        self, query_vec: np.ndarray, k: int,
        edge_types: set[EdgeType] | None,
        scope_filter: MemoryScope | None, agent_filter: str | None,
        tier_filter: set[MemoryTier] | None,
        vector_weight: float = 0.5, graph_weight: float = 0.5,
    ) -> list[RetrievalResult]:
        vector_results = self._retrieve_vector(query_vec, k * 2, scope_filter, agent_filter, tier_filter)
        graph_results = self._retrieve_graph(query_vec, k * 2, edge_types, scope_filter, agent_filter, tier_filter)

        fused: dict[str, RetrievalResult] = {}
        for r in vector_results:
            fused[r.node.id] = RetrievalResult(
                node=r.node,
                score=r.score * vector_weight,
                source_layer="hybrid",
                path=r.path,
            )
        for r in graph_results:
            if r.node.id in fused:
                fused[r.node.id].score += r.score * graph_weight
                if r.path:
                    fused[r.node.id].path = r.path
            else:
                fused[r.node.id] = RetrievalResult(
                    node=r.node,
                    score=r.score * graph_weight,
                    source_layer="hybrid",
                    path=r.path,
                )
        ranked = sorted(fused.values(), key=lambda r: r.score, reverse=True)
        return ranked[:k]

    def _retrieve_multigraph(
        self, query_vec: np.ndarray, k: int,
        scope_filter: MemoryScope | None, agent_filter: str | None,
        tier_filter: set[MemoryTier] | None,
    ) -> list[RetrievalResult]:
        """
        MAGMA-inspired multi-graph retrieval.

        1. Find vector-similar seed nodes
        2. Run personalized PageRank independently on each graph layer
        3. Fuse per-layer rankings with learned or heuristic weights
        """
        seeds = self._find_similar_vectors(query_vec, 5)
        if not seeds:
            return []
        seed_ids = [s[0] for s in seeds]

        layer_weights = {
            EdgeType.SEMANTIC: 0.35,
            EdgeType.TEMPORAL: 0.20,
            EdgeType.CAUSAL: 0.20,
            EdgeType.ENTITY: 0.15,
            EdgeType.HIERARCHICAL: 0.05,
            EdgeType.ASSOCIATIVE: 0.05,
        }

        fused_scores: dict[str, float] = defaultdict(float)
        for et, weight in layer_weights.items():
            layer_results = self.personalized_pagerank(
                seed_ids, edge_types={et}, top_k=k * 2
            )
            if layer_results:
                max_score = max(s for _, s in layer_results)
                for nid, score in layer_results:
                    if self._apply_filters(nid, scope_filter, agent_filter, tier_filter):
                        normalized = score / max_score if max_score > 0 else 0
                        fused_scores[nid] += normalized * weight

        for nid in fused_scores:
            node = self._nodes[nid]
            if node.embedding is not None:
                sim = BaseEmbedding.cosine_similarity(node.embedding, query_vec)
                fused_scores[nid] = 0.4 * sim + 0.6 * fused_scores[nid]

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        results = []
        for nid, score in ranked:
            node = self._nodes[nid]
            node.touch()
            results.append(RetrievalResult(node=node, score=score, source_layer="multigraph"))
        return results

    # ── Consolidation and decay ──────────────────────────────────────

    def find_duplicates(self, threshold: float = 0.92) -> list[tuple[str, str, float]]:
        """Find near-duplicate memory pairs by embedding similarity."""
        if self._dirty_embeddings:
            self._rebuild_embedding_matrix()
        if self._embedding_matrix is None or len(self._embedding_matrix) < 2:
            return []

        dupes = []
        n = len(self._embedding_matrix)
        for i in range(n):
            for j in range(i + 1, n):
                sim = BaseEmbedding.cosine_similarity(
                    self._embedding_matrix[i], self._embedding_matrix[j]
                )
                if sim >= threshold:
                    dupes.append((self._embedding_ids[i], self._embedding_ids[j], sim))
        return dupes

    def merge_nodes(self, keep_id: str, remove_id: str) -> bool:
        """Merge remove_id into keep_id, transferring all edges."""
        keep = self._nodes.get(keep_id)
        remove = self._nodes.get(remove_id)
        if not keep or not remove:
            return False

        keep.importance = max(keep.importance, remove.importance)
        keep.access_count += remove.access_count
        keep.entities = list(set(keep.entities + remove.entities))
        keep.metadata.update(remove.metadata)

        for et, layer in self._layers.items():
            if not layer.has_node(remove_id):
                continue
            for _, target, data in list(layer.out_edges(remove_id, data=True)):
                if target != keep_id:
                    layer.add_edge(keep_id, target, **data)
            for source, _, data in list(layer.in_edges(remove_id, data=True)):
                if source != keep_id:
                    layer.add_edge(source, keep_id, **data)
            layer.remove_node(remove_id)

        del self._nodes[remove_id]
        self._dirty_embeddings = True
        return True

    def decay_all(self, rate_override: float | None = None) -> int:
        """Apply importance decay to all memories. Returns count of memories decayed below threshold."""
        decayed = 0
        for node in self._nodes.values():
            rate = rate_override or node.decay_rate
            hours = node.staleness / 3600
            node.importance *= math.exp(-rate * hours)
            if node.importance < 0.01:
                decayed += 1
        return decayed

    def get_subgraph(
        self,
        center_id: str,
        depth: int = 2,
        edge_types: set[EdgeType] | None = None,
    ) -> dict[str, list[MemoryEdge]]:
        """Extract a local subgraph around a node."""
        traversed = self.bfs(center_id, edge_types, max_depth=depth)
        node_ids = {nid for nid, _ in traversed}
        subgraph: dict[str, list[MemoryEdge]] = {}
        for nid in node_ids:
            edges = self.get_edges(nid, direction="out")
            subgraph[nid] = [e for e in edges if e.target_id in node_ids]
        return subgraph

    # ── Stats ────────────────────────────────────────────────────────

    def stats(self) -> dict:
        edge_counts = {}
        for et, layer in self._layers.items():
            edge_counts[et.name] = layer.number_of_edges()
        return {
            "nodes": self.node_count,
            "edges_by_layer": edge_counts,
            "total_edges": sum(edge_counts.values()),
        }
