"""
MemWeave — Graph-native cross-agent memory fabric.

A novel multi-graph memory architecture for AI agents with:
- Orthogonal graph layers (semantic, temporal, causal, entity)
- Tiered memory (working → short-term → long-term → archival)
- Cross-agent memory sharing with dynamic access control
- Pluggable backends for storage, embeddings, and LLMs
"""

from memweave.core.types import (
    MemoryType,
    MemoryTier,
    MemoryScope,
    EdgeType,
    MemoryNode,
    MemoryEdge,
    RetrievalResult,
)
from memweave.core.graph import MemoryGraph
from memweave.core.agent import AgentMemory
from memweave.core.fabric import MemoryFabric
from memweave.core.config import MemWeaveConfig

__version__ = "0.1.0"

__all__ = [
    "MemoryFabric",
    "AgentMemory",
    "MemoryGraph",
    "MemoryNode",
    "MemoryEdge",
    "MemoryType",
    "MemoryTier",
    "MemoryScope",
    "EdgeType",
    "RetrievalResult",
    "MemWeaveConfig",
]
