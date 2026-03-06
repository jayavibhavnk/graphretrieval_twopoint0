"""
MemWeave Quickstart — copy-paste this and run it.

pip install -e .
python quickstart.py
"""

from memweave import MemoryFabric, MemoryScope, EdgeType
from memweave.core.types import AccessLevel

# ── Step 1: Create the fabric and some agents ────────────────────────

fabric = MemoryFabric()

alice = fabric.create_agent("alice")
bob = fabric.create_agent("bob")

# ── Step 2: Add memories ─────────────────────────────────────────────

alice.add("I prefer Python and use VSCode")
alice.add("The project deadline is March 15")
alice.add("We're building a REST API with FastAPI")
alice.add("The database is PostgreSQL")

bob.add("Deployed the staging server on AWS")
bob.add("CI/CD pipeline takes 40 minutes")
bob.add("Redis cache hit rate is 94%")

# ── Step 3: Recall memories ──────────────────────────────────────────

print("Alice asks: 'What tech are we using?'")
for r in alice.recall("What tech stack are we using?", k=3):
    print(f"  [{r.score:.2f}] {r.node.content}")

print()

# ── Step 4: Cross-agent sharing ──────────────────────────────────────

# By default, agents can't see each other's memories
print("Bob asks about the deadline (no access yet):")
results = bob.recall("deadline", k=3, include_shared=False)
print(f"  Found {len(results)} results (all Bob's own)")
print()

# Grant access
fabric.create_team("dev-team", ["alice", "bob"])

print("Bob asks about the deadline (after team created):")
for r in fabric.query_across_agents("deadline", "bob", k=3):
    print(f"  [{r.node.agent_id}] {r.node.content}")

print()

# ── Step 5: Extract from conversation ────────────────────────────────

print("Extracting memories from a conversation:")
alice.add_conversation([
    {"role": "user", "content": "My name is John and I live in San Francisco"},
    {"role": "user", "content": "I prefer dark mode and use vim keybindings"},
])

for r in alice.recall("user preferences", k=3):
    print(f"  [{r.score:.2f}] {r.node.content}")

print()

# ── Step 6: Get context for LLM injection ────────────────────────────

print("Context string (inject this into your LLM prompt):")
print(alice.recall_context("project status", k=3))
print()

# ── Step 7: Save and load ────────────────────────────────────────────

fabric.save("my_memories.db")
print("Saved to my_memories.db")

loaded = MemoryFabric.load("my_memories.db")
agent = loaded.get_agent("alice")
print("Loaded back. Quick query:")
for r in agent.recall("database", k=2):
    print(f"  {r.node.content}")

import os
os.remove("my_memories.db")
print("\nDone!")
