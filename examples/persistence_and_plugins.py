"""
MemWeave — Persistence & Plugin Example

Demonstrates:
- Saving/loading the entire fabric to SQLite
- Custom plugin registration
- Decorator-based plugin system
"""

import os
import tempfile

from memweave import MemoryFabric, MemoryScope
from memweave.plugins.registry import MemWeavePlugin, register


# ── Custom Plugin: Memory Logger ─────────────────────────────────────

class MemoryLogger(MemWeavePlugin):
    """Logs all memory operations for debugging."""

    name = "memory_logger"
    version = "1.0.0"

    def __init__(self):
        self.log: list[str] = []

    def on_register(self, fabric):
        self.log.append(f"Plugin registered with fabric ({len(fabric.list_agents())} agents)")

    def on_memory_add(self, node):
        self.log.append(f"ADD: [{node.agent_id}] {node.content[:50]}")

    def on_memory_recall(self, query, results):
        self.log.append(f"RECALL: '{query}' → {len(results)} results")
        return results


# ── Register a custom retrieval strategy via decorator ───────────────

@register("retrieval", "keyword_only")
def keyword_retrieval(graph, query, k=10, **kwargs):
    """Simple keyword matching retrieval (no embeddings needed)."""
    query_words = set(query.lower().split())
    scored = []
    for node in graph.nodes():
        content_words = set(node.content.lower().split())
        overlap = len(query_words & content_words)
        if overlap > 0:
            score = overlap / len(query_words)
            scored.append((node, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


# ── Demo ─────────────────────────────────────────────────────────────

fabric = MemoryFabric()

logger = MemoryLogger()
fabric.register_plugin("logger", logger)

agent = fabric.create_agent("demo_agent")

agent.add("Machine learning models need GPU for training")
agent.add("Python is the most popular language for data science")
agent.add("Docker containers provide reproducible environments")
agent.add("Kubernetes orchestrates container workloads at scale")
agent.add("FastAPI is a modern Python web framework")

results = agent.recall("Python web frameworks", k=3)
print("Recall results:")
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

# ── Save to SQLite ───────────────────────────────────────────────────

db_path = os.path.join(tempfile.gettempdir(), "memweave_demo.db")
fabric.save(db_path)
print(f"\nSaved fabric to: {db_path}")

# ── Load from SQLite ─────────────────────────────────────────────────

loaded = MemoryFabric.load(db_path)
print(f"Loaded fabric: {loaded}")

loaded_agent = loaded.get_agent("demo_agent")
if loaded_agent:
    results = loaded_agent.recall("containerization", k=3)
    print("\nRecall from loaded fabric:")
    for r in results:
        print(f"  [{r.score:.3f}] {r.node.content}")

# Clean up
os.remove(db_path)
print(f"\nCleaned up {db_path}")
