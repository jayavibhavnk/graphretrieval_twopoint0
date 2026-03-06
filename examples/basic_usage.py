"""
MemWeave — Basic Usage Example

Demonstrates the core memory operations: add, recall, consolidate.
No external dependencies required (works with just numpy + networkx).
"""

from memweave import MemoryFabric, MemoryType, MemoryScope, MemoryTier

# 1. Create a memory fabric (the global memory mesh)
fabric = MemoryFabric()

# 2. Create an agent
agent = fabric.create_agent("assistant", persona={
    "name": "Ada",
    "role": "Research Assistant",
    "personality": "curious, thorough, precise",
})

# 3. Add memories directly
agent.add("The user's name is John and he works at Google")
agent.add("John prefers Python over JavaScript")
agent.add("The project deadline is March 15, 2026")
agent.add("The project uses FastAPI for the backend")
agent.add("The database is PostgreSQL with pgvector extension")
agent.add("John mentioned he likes dark mode in all applications")

# 4. Add memories with auto-extraction (pattern-based)
agent.add(
    "I work at Google and my name is John. I prefer dark mode and use Python.",
    auto_extract=True,
)

# 5. Add from a conversation
agent.add_conversation([
    {"role": "user", "content": "Can you help me with the API design?"},
    {"role": "assistant", "content": "Sure! What endpoints do you need?"},
    {"role": "user", "content": "I need a /users endpoint and a /projects endpoint"},
    {"role": "assistant", "content": "Got it. REST or GraphQL?"},
    {"role": "user", "content": "REST, and use pagination for list endpoints"},
])

# 6. Recall memories using different strategies
print("=" * 60)
print("VECTOR RETRIEVAL")
print("=" * 60)
results = agent.recall("What does John like?", k=3, strategy="vector")
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

print("\n" + "=" * 60)
print("GRAPH RETRIEVAL")
print("=" * 60)
results = agent.recall("project deadline", k=3, strategy="graph")
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

print("\n" + "=" * 60)
print("HYBRID RETRIEVAL (default)")
print("=" * 60)
results = agent.recall("What tech stack is the project using?", k=5)
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

print("\n" + "=" * 60)
print("MULTIGRAPH RETRIEVAL (MAGMA-style)")
print("=" * 60)
results = agent.recall("Tell me about the user", k=5, strategy="multigraph")
for r in results:
    print(f"  [{r.score:.3f}] {r.node.content}")

# 7. Get LLM-injectable context
print("\n" + "=" * 60)
print("CONTEXT STRING (for LLM injection)")
print("=" * 60)
context = agent.recall_context("What should I know about this project?", k=5)
print(context)

# 8. Working memory
print("\n" + "=" * 60)
print("WORKING MEMORY")
print("=" * 60)
agent.load_to_working("project setup")
print(agent.working_memory_text)

# 9. Consolidation
print("\n" + "=" * 60)
print("CONSOLIDATION")
print("=" * 60)
result = agent.consolidate()
print(f"  Promoted: {result.promoted}")
print(f"  Merged:   {result.merged}")
print(f"  Decayed:  {result.decayed}")
print(f"  Pruned:   {result.pruned}")

# 10. Stats
print("\n" + "=" * 60)
print("STATS")
print("=" * 60)
print(f"  Fabric: {fabric}")
print(f"  Agent stats: {agent.stats()}")
