# MemWeave

**Graph-native cross-agent memory fabric for AI agents.**

MemWeave is a novel memory architecture that combines ideas from MAGMA's multi-graph approach, mem0's extraction pipeline, Letta's tiered memory management, and the latest research on cross-agent memory sharing — into a single, fast, pluggable system.

## What Makes MemWeave Different

| Feature | mem0 | Letta | MemWeave |
|---|---|---|---|
| Memory representation | Flat vectors | Key-value blocks | **Multi-graph** (semantic, temporal, causal, entity layers) |
| Retrieval | Vector similarity | Context window management | **Hybrid**: vector + graph traversal + multi-graph fusion |
| Cross-agent sharing | Per-user scoping | Shared blocks | **Full mesh**: bipartite access graphs, namespaces, subscriptions |
| Memory lifecycle | Add/update/delete | Self-editing blocks | **Tiered consolidation**: working → STM → LTM → archival with decay |
| Dependencies | Cloud APIs | Cloud APIs | **Local-first**: works with just numpy + networkx |

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      MemoryFabric                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                  │
│  │ Agent A  │  │ Agent B  │  │ Agent C  │  ← Per-agent     │
│  │ (private)│  │ (private)│  │ (private)│    memory views   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘                  │
│       │              │              │                        │
│  ┌────┴──────────────┴──────────────┴─────┐                 │
│  │         Shared MemoryGraph             │                 │
│  │  ┌───────────┐  ┌───────────┐          │                 │
│  │  │ Semantic  │  │ Temporal  │  ← Orthogonal              │
│  │  │  Layer    │  │  Layer    │    graph layers             │
│  │  ├───────────┤  ├───────────┤          │                 │
│  │  │  Causal   │  │  Entity   │          │                 │
│  │  │  Layer    │  │  Layer    │          │                 │
│  │  └───────────┘  └───────────┘          │                 │
│  └────────────────────────────────────────┘                 │
│       │              │              │                        │
│  ┌────┴──────────────┴──────────────┴─────┐                 │
│  │     Access Control + Namespaces        │  ← Dynamic      │
│  │  (bipartite graph, teams, TTL rules)   │    sharing      │
│  └────────────────────────────────────────┘                 │
└─────────────────────────────────────────────────────────────┘
```

## Installation

```bash
pip install -e .
```

**Required dependencies:** `numpy`, `networkx` (that's it!)

**Optional:**
```bash
pip install -e ".[openai]"       # OpenAI embeddings + LLM extraction
pip install -e ".[embeddings]"   # sentence-transformers for local semantic embeddings
pip install -e ".[all]"          # everything
```

## Quick Start

```python
from memweave import MemoryFabric, MemoryScope

# Create the fabric
fabric = MemoryFabric()

# Create an agent
agent = fabric.create_agent("assistant", persona={
    "name": "Ada",
    "role": "Research Assistant",
})

# Add memories
agent.add("User's name is John, works at Google")
agent.add("The project deadline is March 15, 2026")
agent.add("The tech stack is Python + FastAPI + PostgreSQL")

# Recall memories (hybrid vector + graph retrieval)
results = agent.recall("What tech does the project use?", k=5)
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

# Get LLM-injectable context
context = agent.recall_context("project setup")
# → "[Memory 1, relevance=0.82] The tech stack is Python + FastAPI..."
```

## Cross-Agent Memory Sharing

The killer feature — multiple agents sharing a memory mesh with fine-grained access control:

```python
from memweave.core.types import AccessLevel

fabric = MemoryFabric()

researcher = fabric.create_agent("researcher")
engineer = fabric.create_agent("engineer")

# Each agent builds private memories
researcher.add("GNN retrieval outperforms BM25 by 15%")
engineer.add("Deployed model v2.1, latency: 45ms")

# Create a team with shared access
fabric.create_team("ml-team", ["researcher", "engineer"])

# Cross-agent queries respect access control
results = fabric.query_across_agents(
    "model performance", requesting_agent="engineer", k=5
)
# → Returns results from both agents' memories

# Broadcast globally
fabric.broadcast_memory("researcher", "New SOTA result on BEIR benchmark")

# Link memories across agents
fabric.link_memories(
    research_finding_id, deployment_id,
    edge_type=EdgeType.CAUSAL, bidirectional=True,
)
```

## Retrieval Strategies

MemWeave offers four retrieval strategies, each suited to different query types:

```python
# Pure vector similarity (fast, good for keyword-like queries)
results = agent.recall("Python frameworks", strategy="vector")

# Graph traversal with A* (follows relationships)
results = agent.recall("project timeline", strategy="graph")

# Hybrid (default): weighted fusion of vector + graph
results = agent.recall("tech stack details", strategy="hybrid")

# Multi-graph fusion (MAGMA-style): independent PageRank
# on each graph layer, then fused
results = agent.recall("cause of the bug", strategy="multigraph")
```

## Memory Tiers

Inspired by CPU cache hierarchy and Letta's tiered memory:

```
Working Memory (L1)  ← Currently in context, immediate access
       ↓ eviction
Short-Term Memory (L2) ← Recent, fast retrieval
       ↓ consolidation (importance-based)
Long-Term Memory (L3)  ← Consolidated, graph-structured
       ↓ aging
Archival Memory (Disk) ← Compressed, rarely accessed
```

```python
# Pin important memories to working memory
agent.pin(memory_id)

# Load relevant memories into working context
agent.load_to_working("current project status")

# Run consolidation (promotes, merges duplicates, decays)
result = agent.consolidate()
print(f"Promoted: {result.promoted}, Merged: {result.merged}")
```

## Memory Extraction

Extract structured memories from conversations automatically:

```python
# Pattern-based extraction (no LLM needed)
agent.add("My name is John and I work at Google", auto_extract=True)
# → Creates: "Name: John", "I work at Google"

# From conversation history
agent.add_conversation([
    {"role": "user", "content": "I prefer dark mode"},
    {"role": "assistant", "content": "Noted!"},
])

# LLM-based extraction (requires OpenAI)
from memweave import MemWeaveConfig
fabric = MemoryFabric(MemWeaveConfig(extraction_backend="openai"))
```

## Persistence

Save and restore the entire memory fabric:

```python
# Save to SQLite
fabric.save("my_memories.db")

# Load from SQLite
fabric = MemoryFabric.load("my_memories.db")
```

## Pluggable Backends

Everything is swappable:

```python
from memweave import MemWeaveConfig

config = MemWeaveConfig(
    embedding_backend="openai",        # or "local", "sentence_transformers"
    storage_backend="sqlite",          # or "memory"
    extraction_backend="openai",       # or None (local pattern matching)
    embedding_dim=1536,                # match your embedding model
)
fabric = MemoryFabric(config)
```

## Key Research Inspirations

- **MAGMA** (arXiv:2601.03236) — Multi-graph orthogonal memory layers
- **mem0** (arXiv:2504.19413) — Scalable memory extraction and consolidation
- **Letta/MemGPT** — Tiered memory with self-editing blocks
- **Collaborative Memory** (arXiv:2505.18279) — Bipartite access control for cross-agent sharing
- **Learning to Share** (arXiv:2602.05965) — Selective memory sharing for parallel agents
- **Graph-based Agent Memory Survey** (arXiv:2602.05665) — Taxonomy of graph memory techniques

## License

MIT
