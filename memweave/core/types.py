"""
Core type definitions for MemWeave.

MemWeave's type system encodes the multi-dimensional nature of memory:
- Memories have a *type* (what kind of knowledge), a *tier* (how accessible),
  a *scope* (who can see it), and exist in multiple *graph layers* simultaneously.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import numpy as np


class MemoryType(Enum):
    """What kind of knowledge the memory represents."""
    EPISODIC = auto()     # events, experiences, conversations
    SEMANTIC = auto()     # facts, concepts, general knowledge
    PROCEDURAL = auto()   # how-to, skills, action sequences
    SENSORY = auto()      # raw observations, perceptions


class MemoryTier(Enum):
    """How accessible the memory is — inspired by CPU cache hierarchy."""
    WORKING = auto()      # L1: currently in context, immediate access
    SHORT_TERM = auto()   # L2: recent, fast retrieval
    LONG_TERM = auto()    # L3: consolidated, graph-structured
    ARCHIVAL = auto()     # Disk: compressed, rarely accessed


class MemoryScope(Enum):
    """Visibility boundary for cross-agent sharing."""
    PRIVATE = auto()      # only the owning agent
    TEAM = auto()         # agents in the same team/namespace
    GLOBAL = auto()       # all agents in the fabric


class EdgeType(Enum):
    """Relationship type — each maps to an orthogonal graph layer."""
    SEMANTIC = auto()     # similarity, topic relatedness
    TEMPORAL = auto()     # before/after, sequence
    CAUSAL = auto()       # caused_by, leads_to
    ENTITY = auto()       # shares_entity, references
    HIERARCHICAL = auto() # part_of, contains, summarizes
    ASSOCIATIVE = auto()  # free-form learned association


class AccessLevel(Enum):
    """Granular access control for cross-agent memory sharing."""
    NONE = auto()
    READ = auto()
    WRITE = auto()
    ADMIN = auto()


@dataclass
class MemoryNode:
    """
    A single unit of memory in the MemWeave graph.

    Each node exists simultaneously in multiple graph layers (semantic,
    temporal, causal, entity) and carries its own importance score that
    decays over time but is reinforced through access.
    """
    content: str
    memory_type: MemoryType = MemoryType.SEMANTIC
    tier: MemoryTier = MemoryTier.SHORT_TERM
    scope: MemoryScope = MemoryScope.PRIVATE
    agent_id: str = ""
    importance: float = 0.5
    embedding: np.ndarray | None = None

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    decay_rate: float = 0.01

    metadata: dict[str, Any] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    content_hash: str = ""

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:16]

    def touch(self) -> None:
        """Record an access, reinforcing this memory."""
        self.last_accessed = time.time()
        self.access_count += 1
        self.importance = min(1.0, self.importance + 0.02)

    @property
    def age(self) -> float:
        """Seconds since creation."""
        return time.time() - self.created_at

    @property
    def staleness(self) -> float:
        """Seconds since last access."""
        return time.time() - self.last_accessed

    @property
    def effective_importance(self) -> float:
        """Importance adjusted for temporal decay and access frequency."""
        time_factor = np.exp(-self.decay_rate * self.staleness / 3600)
        access_factor = min(1.0, np.log1p(self.access_count) / 5)
        return self.importance * (0.6 * time_factor + 0.4 * access_factor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type.name,
            "tier": self.tier.name,
            "scope": self.scope.name,
            "agent_id": self.agent_id,
            "importance": self.importance,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "decay_rate": self.decay_rate,
            "metadata": self.metadata,
            "entities": self.entities,
            "content_hash": self.content_hash,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MemoryNode:
        return cls(
            id=d["id"],
            content=d["content"],
            memory_type=MemoryType[d["memory_type"]],
            tier=MemoryTier[d["tier"]],
            scope=MemoryScope[d["scope"]],
            agent_id=d.get("agent_id", ""),
            importance=d.get("importance", 0.5),
            created_at=d.get("created_at", time.time()),
            last_accessed=d.get("last_accessed", time.time()),
            access_count=d.get("access_count", 0),
            decay_rate=d.get("decay_rate", 0.01),
            metadata=d.get("metadata", {}),
            entities=d.get("entities", []),
            content_hash=d.get("content_hash", ""),
        )


@dataclass
class MemoryEdge:
    """A typed, weighted relationship between two memory nodes."""
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.name,
            "weight": self.weight,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


@dataclass
class RetrievalResult:
    """A scored memory returned from a retrieval query."""
    node: MemoryNode
    score: float
    source_layer: str = "hybrid"
    path: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        preview = self.node.content[:60] + ("..." if len(self.node.content) > 60 else "")
        return f"RetrievalResult(score={self.score:.3f}, layer={self.source_layer}, content='{preview}')"


@dataclass
class AccessRule:
    """A single access control rule in the bipartite access graph."""
    agent_id: str
    target_agent_id: str
    scope: MemoryScope
    level: AccessLevel
    memory_filter: dict[str, Any] | None = None
    expires_at: float | None = None

    @property
    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at
