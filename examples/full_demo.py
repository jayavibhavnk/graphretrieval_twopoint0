"""
MemWeave — Full Interactive Demo

A realistic scenario: a 3-agent AI team (researcher, coder, PM)
working on a project. Shows every major feature with timing benchmarks.
"""

import time
from memweave import MemoryFabric, MemoryScope, MemoryType, MemoryTier, EdgeType
from memweave.core.types import AccessLevel


def timed(label):
    """Simple timing context manager."""
    class Timer:
        def __enter__(self):
            self.start = time.perf_counter()
            return self
        def __exit__(self, *_):
            elapsed = (time.perf_counter() - self.start) * 1000
            print(f"  ⏱  {label}: {elapsed:.1f}ms")
    return Timer()


def section(title):
    print(f"\n{'━' * 70}")
    print(f"  {title}")
    print(f"{'━' * 70}\n")


# ═══════════════════════════════════════════════════════════════════════
section("1. CREATING THE MEMORY FABRIC")
# ═══════════════════════════════════════════════════════════════════════

with timed("Fabric creation"):
    fabric = MemoryFabric()

researcher = fabric.create_agent("researcher", persona={
    "name": "Dr. Sarah Chen",
    "role": "ML Research Scientist",
    "focus": "Graph neural networks, memory architectures",
})
coder = fabric.create_agent("coder", persona={
    "name": "Alex Rivera",
    "role": "Senior ML Engineer",
    "focus": "Model optimization, deployment, MLOps",
})
pm = fabric.create_agent("pm", persona={
    "name": "Jordan Park",
    "role": "Technical Product Manager",
    "focus": "Roadmap, customers, go-to-market",
})

print(f"  Created 3 agents: researcher, coder, pm")
print(f"  {fabric}")


# ═══════════════════════════════════════════════════════════════════════
section("2. BUILDING PRIVATE MEMORIES (each agent's own knowledge)")
# ═══════════════════════════════════════════════════════════════════════

research_memories = [
    "GNN-based retrieval outperforms BM25 by 15% on BEIR benchmark",
    "MAGMA architecture uses 4 orthogonal graph layers: semantic, temporal, causal, entity",
    "Combining temporal and causal graphs improves long-horizon QA by 23%",
    "Adversarial memory adaptation (AMA) uses 3 agents: challenger, evaluator, adapter",
    "mem0 uses vector-based memory, Graphiti uses knowledge graphs — both have tradeoffs",
    "Personalized PageRank on multi-layer graphs gives best retrieval for complex queries",
    "Self-attention memory mechanisms scale O(n^2) — need sub-quadratic alternatives",
    "Episodic memory replay improves few-shot learning by 40% in RL settings",
]

coder_memories = [
    "Deployed model v2.1 to staging — latency dropped from 120ms to 45ms",
    "ONNX export reduces model size by 3x with less than 1% accuracy loss",
    "GPU memory bottleneck on A100 when batch_size exceeds 64",
    "Implemented gradient checkpointing — training memory usage down 60%",
    "New embedding index using HNSW — query time under 5ms for 1M vectors",
    "CI/CD pipeline runs 45 minutes — need to parallelize test suite",
    "Redis cache hit rate at 94% for repeated queries",
    "WebSocket streaming reduces perceived latency by 3x for long responses",
]

pm_memories = [
    "Q1 goal: ship graph-based memory to 3 enterprise customers",
    "Customer Acme Corp needs sub-100ms latency for their chatbot",
    "Customer ByteFlow wants cross-agent memory sharing for their support bots",
    "Board wants 10x improvement in memory retrieval accuracy over baseline",
    "Competitor mem0 raised Series B at $120M valuation",
    "Developer survey: 78% want local-first solution without cloud dependency",
    "Enterprise pricing: $0.02 per 1000 memory operations",
    "Launch date target: March 30, 2026 for public beta",
]

with timed("Adding 24 memories (8 per agent)"):
    for text in research_memories:
        researcher.add(text)
    for text in coder_memories:
        coder.add(text)
    for text in pm_memories:
        pm.add(text)

print(f"  {fabric}")
stats = fabric.stats()
print(f"  Edges auto-created: {stats['graph']['total_edges']}")
print(f"    Semantic: {stats['graph']['edges_by_layer']['SEMANTIC']}")
print(f"    Temporal: {stats['graph']['edges_by_layer']['TEMPORAL']}")
print(f"    Entity:   {stats['graph']['edges_by_layer']['ENTITY']}")


# ═══════════════════════════════════════════════════════════════════════
section("3. SINGLE-AGENT RETRIEVAL (4 strategies compared)")
# ═══════════════════════════════════════════════════════════════════════

query = "How can we make retrieval faster?"
print(f"  Query: \"{query}\"\n")

for strategy in ["vector", "graph", "hybrid", "multigraph"]:
    with timed(f"{strategy.upper()} retrieval"):
        results = researcher.recall(query, k=3, strategy=strategy)
    for r in results:
        print(f"    [{r.score:.3f}] {r.node.content[:70]}...")
    print()


# ═══════════════════════════════════════════════════════════════════════
section("4. MEMORY ISOLATION (agents can't see each other by default)")
# ═══════════════════════════════════════════════════════════════════════

print("  Coder asks about research findings (no access granted yet):")
results = coder.recall("graph neural network research", k=3, include_shared=False)
coder_only = [r for r in results if r.node.agent_id == "coder"]
research_leaked = [r for r in results if r.node.agent_id == "researcher"]
print(f"    Coder's own results: {len(coder_only)}")
print(f"    Researcher's leaked: {len(research_leaked)} (should be 0)")
for r in coder_only:
    print(f"      [{r.score:.3f}] {r.node.content[:65]}...")


# ═══════════════════════════════════════════════════════════════════════
section("5. CROSS-AGENT SHARING (the killer feature)")
# ═══════════════════════════════════════════════════════════════════════

print("  Step 1: Create team with mutual READ access")
fabric.create_team("product-team", ["researcher", "coder", "pm"], mutual_access=AccessLevel.READ)
print(f"    Team created: {fabric._access_control.stats()}\n")

print("  Step 2: PM queries across all agents about customer needs")
with timed("Cross-agent query"):
    results = fabric.query_across_agents(
        "customer requirements and latency", requesting_agent="pm", k=5
    )
for r in results:
    print(f"    [{r.node.agent_id:12}] [{r.score:.3f}] {r.node.content[:60]}...")

print("\n  Step 3: Engineer queries across agents about model performance")
with timed("Cross-agent query"):
    results = fabric.query_across_agents(
        "model accuracy and benchmark results", requesting_agent="coder", k=5
    )
for r in results:
    print(f"    [{r.node.agent_id:12}] [{r.score:.3f}] {r.node.content[:60]}...")


# ═══════════════════════════════════════════════════════════════════════
section("6. MEMORY PROMOTION & BROADCASTING")
# ═══════════════════════════════════════════════════════════════════════

print("  Researcher promotes key findings to TEAM scope:")
for node in list(fabric._graph.nodes()):
    if node.agent_id == "researcher" and ("MAGMA" in node.content or "PageRank" in node.content):
        researcher.promote(node.id, MemoryScope.TEAM)
        print(f"    -> TEAM: {node.content[:60]}...")

print("\n  PM broadcasts launch date to ALL agents:")
bid = fabric.broadcast_memory("pm", "LAUNCH DATE CONFIRMED: March 30, 2026 public beta", importance=0.95)
print(f"    Broadcast ID: {bid}")

print("\n  Everyone can now see the broadcast:")
for agent_id in ["researcher", "coder", "pm"]:
    results = fabric.query_across_agents("launch date", agent_id, k=1)
    if results:
        print(f"    {agent_id:12} sees: {results[0].node.content[:60]}...")


# ═══════════════════════════════════════════════════════════════════════
section("7. CROSS-AGENT MEMORY LINKING (causal chains across agents)")
# ═══════════════════════════════════════════════════════════════════════

research_node = None
eng_node = None
pm_node = None
for n in fabric._graph.nodes():
    if n.agent_id == "researcher" and "GNN" in n.content:
        research_node = n
    if n.agent_id == "coder" and "HNSW" in n.content:
        eng_node = n
    if n.agent_id == "pm" and "accuracy" in n.content:
        pm_node = n

if research_node and eng_node and pm_node:
    fabric.link_memories(research_node.id, eng_node.id, EdgeType.CAUSAL, weight=0.9, bidirectional=True)
    fabric.link_memories(eng_node.id, pm_node.id, EdgeType.CAUSAL, weight=0.8, bidirectional=True)
    print("  Created causal chain:")
    print(f"    Research: \"{research_node.content[:50]}...\"")
    print(f"       |  (causes)")
    print(f"    Engineering: \"{eng_node.content[:50]}...\"")
    print(f"       |  (enables)")
    print(f"    Business: \"{pm_node.content[:50]}...\"")

    print("\n  Graph traversal from research finding:")
    related = researcher.get_related(research_node.id, depth=2, edge_types={EdgeType.CAUSAL})
    for r in related:
        print(f"    [{r.agent_id:12}] {r.content[:60]}...")


# ═══════════════════════════════════════════════════════════════════════
section("8. WORKING MEMORY (context window management)")
# ═══════════════════════════════════════════════════════════════════════

print("  Loading relevant memories into coder's working context:")
with timed("Load to working memory"):
    coder.load_to_working("deployment and latency optimization")

print(f"\n  Working memory ({len(coder.working_memory)} items):")
print(f"  {'─' * 60}")
print(coder.working_memory_text)
print(f"  {'─' * 60}")

print("\n  This text block is ready to inject into any LLM's context window.")
print("  It gives the agent persistent memory across sessions.")


# ═══════════════════════════════════════════════════════════════════════
section("9. CONVERSATION EXTRACTION")
# ═══════════════════════════════════════════════════════════════════════

conversation = [
    {"role": "user", "content": "Hi, I'm Maria from ByteFlow. We need the API to handle 500 requests per second."},
    {"role": "assistant", "content": "Got it, Maria. 500 RPS is achievable with our current architecture."},
    {"role": "user", "content": "We also need the memory system to work with our existing Redis cluster."},
    {"role": "assistant", "content": "We can integrate with Redis. Let me note that requirement."},
    {"role": "user", "content": "Our deadline is April 15. I prefer weekly sync calls on Tuesdays."},
]

print("  Extracting memories from a customer conversation...")
with timed("Conversation extraction"):
    extracted_ids = pm.add_conversation(conversation)
print(f"  Extracted {len(extracted_ids)} memories automatically:\n")

for nid in extracted_ids:
    node = fabric._graph.get_node(nid)
    if node:
        print(f"    [{node.memory_type.name:10}] {node.content[:65]}...")


# ═══════════════════════════════════════════════════════════════════════
section("10. MEMORY CONSOLIDATION (the 'sleep cycle')")
# ═══════════════════════════════════════════════════════════════════════

print("  Before consolidation:")
stats_before = fabric.stats()
print(f"    Total nodes: {stats_before['graph']['nodes']}")
print(f"    Total edges: {stats_before['graph']['total_edges']}")

with timed("Full fabric consolidation"):
    result = fabric.consolidate_all()

print(f"\n  Consolidation results:")
print(f"    Promoted STM→LTM:  {result.promoted}")
print(f"    Merged duplicates: {result.merged}")
print(f"    Decayed below threshold: {result.decayed}")
print(f"    Pruned dead memories: {result.pruned}")

print(f"\n  After consolidation:")
stats_after = fabric.stats()
print(f"    Total nodes: {stats_after['graph']['nodes']}")
print(f"    Total edges: {stats_after['graph']['total_edges']}")


# ═══════════════════════════════════════════════════════════════════════
section("11. PERSISTENCE (save & reload)")
# ═══════════════════════════════════════════════════════════════════════

import os, tempfile
db_path = os.path.join(tempfile.gettempdir(), "memweave_full_demo.db")

with timed("Save to SQLite"):
    fabric.save(db_path)

file_size = os.path.getsize(db_path) / 1024
print(f"  Saved to: {db_path}")
print(f"  File size: {file_size:.1f} KB")

with timed("Load from SQLite"):
    loaded = MemoryFabric.load(db_path)

print(f"  Loaded: {loaded}")

print("\n  Query from loaded fabric:")
loaded_coder = loaded.get_agent("coder")
if loaded_coder:
    results = loaded_coder.recall("latency optimization", k=3)
    for r in results:
        print(f"    [{r.score:.3f}] {r.node.content[:65]}...")

os.remove(db_path)


# ═══════════════════════════════════════════════════════════════════════
section("12. SPEED BENCHMARKS")
# ═══════════════════════════════════════════════════════════════════════

import statistics

def benchmark(fn, label, runs=100):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    avg = statistics.mean(times)
    p50 = statistics.median(times)
    p99 = sorted(times)[int(0.99 * len(times))]
    print(f"  {label:40} avg={avg:.2f}ms  p50={p50:.2f}ms  p99={p99:.2f}ms")

print(f"  Benchmarking with {fabric._graph.node_count} nodes, {fabric._graph.stats()['total_edges']} edges\n")

benchmark(lambda: coder.add("benchmark memory test"), "Memory ADD", runs=100)
benchmark(lambda: coder.recall("deployment latency", k=5, strategy="vector"), "Vector RECALL (k=5)", runs=100)
benchmark(lambda: coder.recall("deployment latency", k=5, strategy="graph"), "Graph RECALL (k=5)", runs=100)
benchmark(lambda: coder.recall("deployment latency", k=5, strategy="hybrid"), "Hybrid RECALL (k=5)", runs=100)
benchmark(lambda: coder.recall("deployment latency", k=5, strategy="multigraph"), "MultiGraph RECALL (k=5)", runs=100)
benchmark(lambda: fabric.query_across_agents("optimization", "pm", k=5), "Cross-agent QUERY (k=5)", runs=100)
benchmark(lambda: coder.recall_context("current status", k=5), "Context generation (k=5)", runs=100)


# ═══════════════════════════════════════════════════════════════════════
section("13. FINAL STATS")
# ═══════════════════════════════════════════════════════════════════════

final_stats = fabric.stats()
print(f"  Agents:       {final_stats['agents']}")
print(f"  Agent IDs:    {final_stats['agent_ids']}")
print(f"  Total nodes:  {final_stats['graph']['nodes']}")
print(f"  Total edges:  {final_stats['graph']['total_edges']}")
print(f"  Edge layers:")
for layer, count in final_stats['graph']['edges_by_layer'].items():
    bar = '█' * (count // 5) if count > 0 else ''
    print(f"    {layer:15} {count:4}  {bar}")
print(f"  Access rules: {final_stats['access_control']['active_rules']} active")
print(f"  Teams:        {final_stats['access_control']['teams']}")

for agent_id in fabric.list_agents():
    agent = fabric.get_agent(agent_id)
    s = agent.stats()
    print(f"\n  Agent '{agent_id}':")
    print(f"    Memories: {s['total_memories']}  |  Working: {s['working_memory_size']}")
    print(f"    By tier: {s['by_tier']}")
    print(f"    By type: {s['by_type']}")


print(f"\n{'━' * 70}")
print(f"  Demo complete. All operations ran locally with zero external APIs.")
print(f"  Dependencies: numpy + networkx only.")
print(f"{'━' * 70}\n")
