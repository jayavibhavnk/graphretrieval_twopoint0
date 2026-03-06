"""MemWeave configuration."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MemWeaveConfig:
    """Global configuration for a MemWeave instance."""

    # Memory tiers
    working_memory_capacity: int = 20
    short_term_capacity: int = 200
    long_term_capacity: int = 10_000

    # Consolidation
    consolidation_interval: float = 300.0       # seconds between auto-consolidation
    stm_to_ltm_threshold: float = 0.4           # min importance to promote STM → LTM
    ltm_to_archival_age: float = 86400.0 * 30   # 30 days before archival
    similarity_merge_threshold: float = 0.92     # cosine sim to merge duplicates

    # Decay
    default_decay_rate: float = 0.01
    archival_decay_rate: float = 0.001

    # Retrieval
    default_top_k: int = 10
    hybrid_vector_weight: float = 0.5
    hybrid_graph_weight: float = 0.5

    # Embedding
    embedding_dim: int = 384
    embedding_backend: str = "local"  # "local" | "openai" | "sentence_transformers"

    # Storage
    storage_backend: str = "memory"   # "memory" | "sqlite"
    sqlite_path: str = "memweave.db"

    # Cross-agent
    enable_cross_agent: bool = True
    default_scope: str = "private"

    # LLM extraction
    extraction_backend: str | None = None  # None | "openai"
    extraction_model: str = "gpt-4o-mini"

    # Graph
    max_edges_per_node: int = 50
    auto_entity_extraction: bool = True
    auto_temporal_linking: bool = True

    # Plugin
    plugin_dirs: list[str] = field(default_factory=list)
