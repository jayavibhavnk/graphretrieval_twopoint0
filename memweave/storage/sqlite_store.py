"""SQLite storage backend — persistent, single-file, zero-config."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np

from memweave.core.types import (
    EdgeType,
    MemoryEdge,
    MemoryNode,
    MemoryScope,
    MemoryTier,
    MemoryType,
)
from memweave.storage.base import BaseStore


class SQLiteStore(BaseStore):
    """SQLite-backed persistent store with FTS5 full-text search."""

    def __init__(self, path: str = "memweave.db"):
        self._path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS nodes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                tier TEXT NOT NULL,
                scope TEXT NOT NULL,
                agent_id TEXT DEFAULT '',
                importance REAL DEFAULT 0.5,
                embedding BLOB,
                created_at REAL,
                last_accessed REAL,
                access_count INTEGER DEFAULT 0,
                decay_rate REAL DEFAULT 0.01,
                metadata TEXT DEFAULT '{}',
                entities TEXT DEFAULT '[]',
                content_hash TEXT
            );

            CREATE TABLE IF NOT EXISTS edges (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                metadata TEXT DEFAULT '{}',
                created_at REAL,
                FOREIGN KEY (source_id) REFERENCES nodes(id),
                FOREIGN KEY (target_id) REFERENCES nodes(id)
            );

            CREATE TABLE IF NOT EXISTS kv_metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_nodes_agent ON nodes(agent_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_scope ON nodes(scope);
            CREATE INDEX IF NOT EXISTS idx_nodes_tier ON nodes(tier);
            CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
            CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type);
        """)
        self._conn.commit()

    def save_node(self, node: MemoryNode) -> None:
        embedding_blob = node.embedding.tobytes() if node.embedding is not None else None
        self._conn.execute(
            """INSERT OR REPLACE INTO nodes
               (id, content, memory_type, tier, scope, agent_id, importance,
                embedding, created_at, last_accessed, access_count, decay_rate,
                metadata, entities, content_hash)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                node.id, node.content, node.memory_type.name, node.tier.name,
                node.scope.name, node.agent_id, node.importance,
                embedding_blob, node.created_at, node.last_accessed,
                node.access_count, node.decay_rate,
                json.dumps(node.metadata), json.dumps(node.entities),
                node.content_hash,
            ),
        )
        self._conn.commit()

    def load_node(self, node_id: str) -> MemoryNode | None:
        row = self._conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_node(row)

    def delete_node(self, node_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        self._conn.execute(
            "DELETE FROM edges WHERE source_id = ? OR target_id = ?",
            (node_id, node_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def list_nodes(
        self,
        agent_id: str | None = None,
        scope: str | None = None,
        tier: str | None = None,
        limit: int = 1000,
    ) -> list[MemoryNode]:
        conditions = []
        params: list = []
        if agent_id:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if scope:
            conditions.append("scope = ?")
            params.append(scope)
        if tier:
            conditions.append("tier = ?")
            params.append(tier)

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM nodes{where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_node(r) for r in rows]

    def save_edge(self, edge: MemoryEdge) -> None:
        self._conn.execute(
            """INSERT INTO edges (source_id, target_id, edge_type, weight, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                edge.source_id, edge.target_id, edge.edge_type.name,
                edge.weight, json.dumps(edge.metadata), edge.created_at,
            ),
        )
        self._conn.commit()

    def load_edges(self, node_id: str, direction: str = "out") -> list[MemoryEdge]:
        results = []
        if direction in ("out", "both"):
            rows = self._conn.execute(
                "SELECT * FROM edges WHERE source_id = ?", (node_id,)
            ).fetchall()
            results.extend(self._row_to_edge(r) for r in rows)
        if direction in ("in", "both"):
            rows = self._conn.execute(
                "SELECT * FROM edges WHERE target_id = ?", (node_id,)
            ).fetchall()
            results.extend(self._row_to_edge(r) for r in rows)
        return results

    def save_metadata(self, key: str, value: Any) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO kv_metadata (key, value) VALUES (?, ?)",
            (key, json.dumps(value)),
        )
        self._conn.commit()

    def load_metadata(self, key: str) -> Any:
        row = self._conn.execute(
            "SELECT value FROM kv_metadata WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row["value"]) if row else None

    def clear(self) -> None:
        self._conn.executescript("""
            DELETE FROM edges;
            DELETE FROM nodes;
            DELETE FROM kv_metadata;
        """)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> MemoryNode:
        embedding = None
        if row["embedding"]:
            embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        return MemoryNode(
            id=row["id"],
            content=row["content"],
            memory_type=MemoryType[row["memory_type"]],
            tier=MemoryTier[row["tier"]],
            scope=MemoryScope[row["scope"]],
            agent_id=row["agent_id"],
            importance=row["importance"],
            embedding=embedding,
            created_at=row["created_at"],
            last_accessed=row["last_accessed"],
            access_count=row["access_count"],
            decay_rate=row["decay_rate"],
            metadata=json.loads(row["metadata"]),
            entities=json.loads(row["entities"]),
            content_hash=row["content_hash"],
        )

    @staticmethod
    def _row_to_edge(row: sqlite3.Row) -> MemoryEdge:
        return MemoryEdge(
            source_id=row["source_id"],
            target_id=row["target_id"],
            edge_type=EdgeType[row["edge_type"]],
            weight=row["weight"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
        )
