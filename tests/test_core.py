"""Comprehensive tests for MemWeave core functionality."""

import time
import pytest
import numpy as np

from memweave import (
    MemoryFabric,
    MemoryGraph,
    MemoryNode,
    MemoryEdge,
    MemoryType,
    MemoryTier,
    MemoryScope,
    EdgeType,
    MemWeaveConfig,
)
from memweave.core.embeddings import LocalEmbedding, BaseEmbedding
from memweave.core.consolidation import ConsolidationEngine
from memweave.core.types import AccessLevel
from memweave.sharing.access_control import AccessControl
from memweave.extraction.extractor import LocalExtractor


# ── Embedding Tests ──────────────────────────────────────────────────

class TestLocalEmbedding:
    def test_embed_returns_correct_dim(self):
        emb = LocalEmbedding(dim=128)
        vec = emb.embed("hello world")
        assert vec.shape == (128,)

    def test_embed_deterministic(self):
        emb = LocalEmbedding(dim=128)
        v1 = emb.embed("test sentence")
        v2 = emb.embed("test sentence")
        assert np.allclose(v1, v2)

    def test_similar_texts_higher_similarity(self):
        emb = LocalEmbedding(dim=256)
        v1 = emb.embed("machine learning models")
        v2 = emb.embed("deep learning models")
        v3 = emb.embed("cooking recipes for pasta")
        sim_12 = BaseEmbedding.cosine_similarity(v1, v2)
        sim_13 = BaseEmbedding.cosine_similarity(v1, v3)
        assert sim_12 > sim_13

    def test_empty_text(self):
        emb = LocalEmbedding(dim=128)
        vec = emb.embed("")
        assert vec.shape == (128,)
        assert np.allclose(vec, 0)

    def test_batch_embed(self):
        emb = LocalEmbedding(dim=128)
        vecs = emb.embed_batch(["hello", "world", "test"])
        assert vecs.shape == (3, 128)

    def test_idf_update(self):
        emb = LocalEmbedding(dim=128)
        emb.update_idf("machine learning is great")
        emb.update_idf("deep learning is also great")
        assert emb._doc_count == 2
        assert "learning" in emb._idf


# ── MemoryNode Tests ─────────────────────────────────────────────────

class TestMemoryNode:
    def test_creation(self):
        node = MemoryNode(content="test memory")
        assert node.content == "test memory"
        assert len(node.id) == 16
        assert node.memory_type == MemoryType.SEMANTIC
        assert node.tier == MemoryTier.SHORT_TERM

    def test_touch_reinforces(self):
        node = MemoryNode(content="test", importance=0.5)
        old_importance = node.importance
        node.touch()
        assert node.access_count == 1
        assert node.importance > old_importance

    def test_effective_importance(self):
        node = MemoryNode(content="test", importance=0.8)
        ei = node.effective_importance
        assert 0.0 <= ei <= 1.0

    def test_serialization_roundtrip(self):
        node = MemoryNode(
            content="test",
            memory_type=MemoryType.EPISODIC,
            entities=["Alice", "Bob"],
            metadata={"source": "chat"},
        )
        d = node.to_dict()
        restored = MemoryNode.from_dict(d)
        assert restored.content == node.content
        assert restored.memory_type == node.memory_type
        assert restored.entities == node.entities


# ── MemoryGraph Tests ────────────────────────────────────────────────

class TestMemoryGraph:
    def setup_method(self):
        self.graph = MemoryGraph()

    def test_add_and_get_node(self):
        node = MemoryNode(content="test memory", agent_id="a1")
        nid = self.graph.add_node(node)
        retrieved = self.graph.get_node(nid)
        assert retrieved is not None
        assert retrieved.content == "test memory"

    def test_remove_node(self):
        node = MemoryNode(content="to remove")
        nid = self.graph.add_node(node)
        assert self.graph.remove_node(nid)
        assert self.graph.get_node(nid) is None

    def test_auto_semantic_linking(self):
        self.graph.add_node(MemoryNode(content="Python programming language"))
        self.graph.add_node(MemoryNode(content="Python coding tutorial"))
        stats = self.graph.stats()
        assert stats["edges_by_layer"]["SEMANTIC"] > 0

    def test_vector_retrieval(self):
        self.graph.add_node(MemoryNode(content="cats are cute animals"))
        self.graph.add_node(MemoryNode(content="dogs are loyal pets"))
        self.graph.add_node(MemoryNode(content="quantum physics equations"))

        results = self.graph.retrieve("cute pets", k=2, strategy="vector")
        assert len(results) > 0
        contents = [r.node.content for r in results]
        assert any("cats" in c or "dogs" in c for c in contents)

    def test_hybrid_retrieval(self):
        for text in [
            "neural networks for NLP",
            "transformer architecture attention",
            "cooking Italian pasta",
            "graph neural networks",
            "backpropagation algorithm",
        ]:
            self.graph.add_node(MemoryNode(content=text, agent_id="test"))

        results = self.graph.retrieve("deep learning models", k=3, strategy="hybrid")
        assert len(results) > 0

    def test_multigraph_retrieval(self):
        for text in [
            "the meeting happened on Monday",
            "the decision was made on Tuesday",
            "implementation started on Wednesday",
        ]:
            self.graph.add_node(MemoryNode(content=text, agent_id="test"))

        results = self.graph.retrieve("weekly timeline", k=3, strategy="multigraph")
        assert len(results) > 0

    def test_bfs(self):
        n1 = self.graph.add_node(MemoryNode(content="start node"))
        n2 = self.graph.add_node(MemoryNode(content="connected node"))
        self.graph.add_edge(MemoryEdge(
            source_id=n1, target_id=n2,
            edge_type=EdgeType.ASSOCIATIVE, weight=1.0,
        ))
        traversed = self.graph.bfs(n1, max_depth=2)
        node_ids = [nid for nid, _ in traversed]
        assert n1 in node_ids
        assert n2 in node_ids

    def test_find_duplicates(self):
        self.graph.add_node(MemoryNode(content="the quick brown fox jumps"))
        self.graph.add_node(MemoryNode(content="the quick brown fox jumps"))
        dupes = self.graph.find_duplicates(threshold=0.9)
        assert len(dupes) > 0

    def test_merge_nodes(self):
        n1 = self.graph.add_node(MemoryNode(content="memory A", importance=0.8))
        n2 = self.graph.add_node(MemoryNode(content="memory B", importance=0.3))
        assert self.graph.merge_nodes(n1, n2)
        assert self.graph.get_node(n1) is not None
        assert self.graph.get_node(n2) is None


# ── AgentMemory Tests ────────────────────────────────────────────────

class TestAgentMemory:
    def setup_method(self):
        self.fabric = MemoryFabric()
        self.agent = self.fabric.create_agent("test_agent")

    def test_add_and_recall(self):
        self.agent.add("Python is great for ML")
        results = self.agent.recall("machine learning languages", k=3)
        assert len(results) > 0

    def test_working_memory(self):
        self.agent.add("important fact", tier=MemoryTier.WORKING)
        wm = self.agent.working_memory
        assert len(wm) > 0

    def test_working_memory_text(self):
        self.agent.add("fact one", tier=MemoryTier.WORKING)
        self.agent.add("fact two", tier=MemoryTier.WORKING)
        text = self.agent.working_memory_text
        assert "fact one" in text
        assert "fact two" in text

    def test_pin_and_unpin(self):
        nid = self.agent.add("pinnable memory")
        self.agent.pin(nid)
        assert nid in [n.id for n in self.agent.working_memory if n]
        self.agent.unpin(nid)
        assert nid not in [n.id for n in self.agent.working_memory if n]

    def test_forget(self):
        nid = self.agent.add("forgettable")
        assert self.agent.forget(nid)
        results = self.agent.recall("forgettable", k=1)
        assert all(r.node.id != nid for r in results)

    def test_promote_scope(self):
        nid = self.agent.add("team knowledge", scope=MemoryScope.PRIVATE)
        assert self.agent.promote(nid, MemoryScope.TEAM)
        node = self.fabric._graph.get_node(nid)
        assert node.scope == MemoryScope.TEAM

    def test_add_conversation(self):
        ids = self.agent.add_conversation([
            {"role": "user", "content": "My name is Alice and I work at NASA"},
            {"role": "assistant", "content": "Nice to meet you!"},
        ])
        assert len(ids) > 0

    def test_persona(self):
        self.agent.set_persona(name="TestBot", role="Tester")
        assert self.agent.get_persona()["name"] == "TestBot"

    def test_stats(self):
        self.agent.add("stat test memory")
        stats = self.agent.stats()
        assert stats["agent_id"] == "test_agent"
        assert stats["total_memories"] > 0


# ── Cross-Agent Tests ────────────────────────────────────────────────

class TestCrossAgent:
    def setup_method(self):
        self.fabric = MemoryFabric()
        self.alice = self.fabric.create_agent("alice")
        self.bob = self.fabric.create_agent("bob")

    def test_isolated_by_default(self):
        self.alice.add("alice secret")
        results = self.bob.recall("alice secret", k=3, include_shared=False)
        assert all(r.node.agent_id != "alice" for r in results)

    def test_grant_access(self):
        self.alice.add("shared knowledge about AI")
        self.fabric.grant_access("bob", "alice", AccessLevel.READ)
        results = self.fabric.query_across_agents("AI knowledge", "bob", k=3)
        alice_results = [r for r in results if r.node.agent_id == "alice"]
        assert len(alice_results) > 0

    def test_team_sharing(self):
        self.fabric.create_team("team-alpha", ["alice", "bob"])
        self.alice.add("team fact about deployment", scope=MemoryScope.TEAM)
        results = self.fabric.query_across_agents("deployment", "bob", k=3)
        assert len(results) > 0

    def test_broadcast(self):
        bid = self.fabric.broadcast_memory("alice", "Global announcement")
        results = self.fabric.query_across_agents("announcement", "bob", k=3)
        assert any(r.node.scope == MemoryScope.GLOBAL for r in results)

    def test_cross_agent_linking(self):
        a_id = self.alice.add("alice's research finding")
        b_id = self.bob.add("bob's implementation detail")
        self.fabric.link_memories(a_id, b_id, EdgeType.CAUSAL, bidirectional=True)
        edges = self.fabric._graph.get_edges(a_id, direction="out")
        assert any(e.target_id == b_id for e in edges)


# ── AccessControl Tests ──────────────────────────────────────────────

class TestAccessControl:
    def setup_method(self):
        self.ac = AccessControl()

    def test_self_access(self):
        assert self.ac.check("agent1", "agent1")

    def test_grant_and_check(self):
        self.ac.grant("reader", "writer", AccessLevel.READ)
        assert self.ac.check("reader", "writer", AccessLevel.READ)
        assert not self.ac.check("reader", "writer", AccessLevel.WRITE)

    def test_revoke(self):
        self.ac.grant("a", "b", AccessLevel.READ)
        self.ac.revoke("a", "b")
        assert not self.ac.check("a", "b", AccessLevel.READ)

    def test_team_access(self):
        self.ac.create_team("team1", ["a", "b", "c"])
        self.ac.grant_team("team1", AccessLevel.READ)
        assert self.ac.check("a", "b", AccessLevel.READ)

    def test_ttl_expiry(self):
        self.ac.grant("a", "b", AccessLevel.READ, ttl=0.01)
        time.sleep(0.02)
        assert not self.ac.check("a", "b", AccessLevel.READ)


# ── Consolidation Tests ─────────────────────────────────────────────

class TestConsolidation:
    def test_promotion(self):
        fabric = MemoryFabric()
        agent = fabric.create_agent("test")
        nid = agent.add("important memory", importance=0.8)
        result = agent.consolidate()
        node = fabric._graph.get_node(nid)
        assert node.tier in (MemoryTier.SHORT_TERM, MemoryTier.LONG_TERM)

    def test_duplicate_merge(self):
        fabric = MemoryFabric()
        agent = fabric.create_agent("test")
        agent.add("the quick brown fox jumps over the lazy dog")
        agent.add("the quick brown fox jumps over the lazy dog")
        before = fabric._graph.node_count
        result = agent.consolidate()
        assert result.merged > 0 or fabric._graph.node_count <= before


# ── Extraction Tests ─────────────────────────────────────────────────

class TestExtraction:
    def test_entity_extraction(self):
        ext = LocalExtractor()
        result = ext.extract_from_text("My name is John and I work at Google")
        assert len(result.entities) > 0

    def test_preference_extraction(self):
        ext = LocalExtractor()
        result = ext.extract_from_text("I prefer Python over JavaScript")
        assert len(result.memories) > 0

    def test_conversation_extraction(self):
        ext = LocalExtractor()
        result = ext.extract_from_conversation([
            {"role": "user", "content": "I live in San Francisco"},
            {"role": "assistant", "content": "Great city!"},
        ])
        assert len(result.memories) > 0


# ── Persistence Tests ────────────────────────────────────────────────

class TestPersistence:
    def test_save_and_load(self, tmp_path):
        db_path = str(tmp_path / "test.db")

        fabric = MemoryFabric()
        agent = fabric.create_agent("persist_test")
        agent.add("persistent memory about databases")
        agent.add("another persistent memory about APIs")
        fabric.save(db_path)

        loaded = MemoryFabric.load(db_path)
        assert loaded._graph.node_count >= 2
        loaded_agent = loaded.get_agent("persist_test")
        assert loaded_agent is not None
        results = loaded_agent.recall("databases", k=3)
        assert len(results) > 0


# ── Integration Test ─────────────────────────────────────────────────

class TestIntegration:
    def test_full_workflow(self):
        """End-to-end test of the complete MemWeave workflow."""
        fabric = MemoryFabric()

        alice = fabric.create_agent("alice", persona={"role": "researcher"})
        bob = fabric.create_agent("bob", persona={"role": "engineer"})

        alice.add("Transformer models use self-attention mechanisms")
        alice.add("BERT is a bidirectional transformer model")
        alice.add("GPT uses causal (left-to-right) attention")

        bob.add("Deployed BERT model to production with ONNX")
        bob.add("GPU inference takes 15ms per request")
        bob.add("Need to optimize batch processing pipeline")

        r1 = alice.recall("attention mechanisms", k=2)
        assert len(r1) > 0

        fabric.create_team("ml-team", ["alice", "bob"])

        r2 = fabric.query_across_agents("model deployment", "alice", k=3)
        assert len(r2) > 0

        fabric.broadcast_memory("alice", "New paper: MemWeave achieves SOTA on memory benchmarks")
        r3 = fabric.query_across_agents("MemWeave paper benchmarks", "bob", k=5)
        assert any(r.node.scope == MemoryScope.GLOBAL for r in r3)

        result = fabric.consolidate_all()
        assert isinstance(result.promoted, int)

        stats = fabric.stats()
        assert stats["agents"] == 2
        assert stats["graph"]["nodes"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
