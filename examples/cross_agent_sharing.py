"""
MemWeave — Cross-Agent Memory Sharing Example

Demonstrates the novel cross-agent memory mesh:
- Multiple agents with isolated private memories
- Team-based sharing with access control
- Cross-agent queries
- Memory broadcasting
- Subscription-based reactive sharing
"""

from memweave import MemoryFabric, MemoryScope, MemoryType, EdgeType
from memweave.core.types import AccessLevel

fabric = MemoryFabric()

# ── Create agents with different roles ───────────────────────────────

researcher = fabric.create_agent("researcher", persona={
    "name": "Dr. Chen",
    "role": "Research Scientist",
    "specialty": "NLP and knowledge graphs",
})

engineer = fabric.create_agent("engineer", persona={
    "name": "Alex",
    "role": "ML Engineer",
    "specialty": "model deployment and optimization",
})

pm = fabric.create_agent("pm", persona={
    "name": "Jordan",
    "role": "Product Manager",
    "specialty": "roadmap and stakeholder management",
})

# ── Each agent builds private memories ───────────────────────────────

researcher.add("Found that GNN-based retrieval outperforms BM25 by 15% on BEIR benchmark")
researcher.add("The MAGMA architecture uses 4 orthogonal graph layers for memory")
researcher.add("Hypothesis: combining temporal and causal graphs improves long-horizon QA")
researcher.add("Read paper on adversarial memory adaptation (AMA) — promising approach")

engineer.add("Deployed model v2.1 to staging — latency dropped from 120ms to 45ms")
engineer.add("ONNX export reduces model size by 3x with <1% accuracy loss")
engineer.add("GPU memory bottleneck on A100 when batch_size > 64")
engineer.add("Need to implement gradient checkpointing for training efficiency")

pm.add("Q1 goal: ship graph-based memory to 3 enterprise customers")
pm.add("Customer Acme Corp needs sub-100ms latency for their chatbot")
pm.add("Board wants to see 10x improvement in memory retrieval accuracy")
pm.add("Competitor Mem0 just raised Series B — need to differentiate on graph-native features")

# ── Create a team with shared access ────────────────────────────────

fabric.create_team("core-team", ["researcher", "engineer", "pm"], mutual_access=AccessLevel.READ)

# ── Promote key memories to team scope ───────────────────────────────

print("=" * 60)
print("PROMOTING MEMORIES TO TEAM SCOPE")
print("=" * 60)

for node in list(fabric._graph.nodes()):
    if node.agent_id == "researcher" and "MAGMA" in node.content:
        researcher.promote(node.id, MemoryScope.TEAM)
        print(f"  Researcher shared: {node.content[:60]}...")
    if node.agent_id == "engineer" and "latency" in node.content:
        engineer.promote(node.id, MemoryScope.TEAM)
        print(f"  Engineer shared: {node.content[:60]}...")
    if node.agent_id == "pm" and "latency" in node.content:
        pm.promote(node.id, MemoryScope.TEAM)
        print(f"  PM shared: {node.content[:60]}...")

# ── Cross-agent queries ──────────────────────────────────────────────

print("\n" + "=" * 60)
print("CROSS-AGENT QUERY: PM asks about latency")
print("=" * 60)
results = fabric.query_across_agents("What is the current latency?", "pm", k=5)
for r in results:
    print(f"  [{r.node.agent_id}] [{r.score:.3f}] {r.node.content}")

print("\n" + "=" * 60)
print("CROSS-AGENT QUERY: Engineer asks about research findings")
print("=" * 60)
results = fabric.query_across_agents("What research approaches look promising?", "engineer", k=5)
for r in results:
    print(f"  [{r.node.agent_id}] [{r.score:.3f}] {r.node.content}")

# ── Broadcast a global memory ───────────────────────────────────────

print("\n" + "=" * 60)
print("BROADCASTING GLOBAL MEMORY")
print("=" * 60)
broadcast_id = fabric.broadcast_memory(
    "pm",
    "IMPORTANT: All hands meeting on Friday to discuss Q2 roadmap",
    importance=0.9,
)
print(f"  Broadcast memory ID: {broadcast_id}")

results = fabric.query_across_agents("upcoming meetings", "engineer", k=3)
for r in results:
    print(f"  [{r.node.agent_id}] [{r.score:.3f}] {r.node.content}")

# ── Cross-agent memory linking ───────────────────────────────────────

print("\n" + "=" * 60)
print("CROSS-AGENT MEMORY LINKING")
print("=" * 60)

research_nodes = [n for n in fabric._graph.nodes() if n.agent_id == "researcher" and "GNN" in n.content]
eng_nodes = [n for n in fabric._graph.nodes() if n.agent_id == "engineer" and "latency" in n.content]

if research_nodes and eng_nodes:
    fabric.link_memories(
        research_nodes[0].id,
        eng_nodes[0].id,
        edge_type=EdgeType.CAUSAL,
        weight=0.8,
        bidirectional=True,
    )
    print(f"  Linked: '{research_nodes[0].content[:50]}...'")
    print(f"     <-> '{eng_nodes[0].content[:50]}...'")
    print("  (causal: better retrieval → lower latency)")

# ── Stats ────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("FABRIC STATS")
print("=" * 60)
stats = fabric.stats()
print(f"  Agents: {stats['agent_ids']}")
print(f"  Total nodes: {stats['graph']['nodes']}")
print(f"  Total edges: {stats['graph']['total_edges']}")
print(f"  Edges by layer: {stats['graph']['edges_by_layer']}")
print(f"  Access rules: {stats['access_control']}")
