"""
Dynamic access control via bipartite access graphs.

Inspired by "Collaborative Memory" (arXiv:2505.18279), this implements
asymmetric, time-evolving access controls between agents and memory
resources using a bipartite graph model.

The access graph has two node types: agents and memory namespaces.
Edges encode permissions (read/write/admin) with optional expiration
and memory-type filters.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

from memweave.core.types import AccessLevel, AccessRule, MemoryScope, MemoryType


class AccessControl:
    """
    Manages the bipartite access graph between agents and memory resources.

    Supports:
    - Asymmetric permissions (A can read B's memories, but not vice versa)
    - Time-expiring grants
    - Memory-type filters (e.g., only share SEMANTIC memories)
    - Team-based group permissions
    """

    def __init__(self):
        self._rules: list[AccessRule] = []
        self._teams: dict[str, set[str]] = defaultdict(set)

    def grant(
        self,
        agent_id: str,
        target_agent_id: str,
        level: AccessLevel = AccessLevel.READ,
        scope: MemoryScope = MemoryScope.TEAM,
        memory_filter: dict | None = None,
        ttl: float | None = None,
    ) -> None:
        """Grant agent_id access to target_agent_id's memories."""
        rule = AccessRule(
            agent_id=agent_id,
            target_agent_id=target_agent_id,
            scope=scope,
            level=level,
            memory_filter=memory_filter,
            expires_at=time.time() + ttl if ttl else None,
        )
        self._rules.append(rule)

    def revoke(self, agent_id: str, target_agent_id: str) -> int:
        """Revoke all access rules from agent_id to target_agent_id."""
        before = len(self._rules)
        self._rules = [
            r for r in self._rules
            if not (r.agent_id == agent_id and r.target_agent_id == target_agent_id)
        ]
        return before - len(self._rules)

    def check(
        self,
        agent_id: str,
        target_agent_id: str,
        required_level: AccessLevel = AccessLevel.READ,
    ) -> bool:
        """Check if agent_id has at least required_level access to target_agent_id's memories."""
        if agent_id == target_agent_id:
            return True

        level_order = {
            AccessLevel.NONE: 0,
            AccessLevel.READ: 1,
            AccessLevel.WRITE: 2,
            AccessLevel.ADMIN: 3,
        }
        required_val = level_order[required_level]

        for rule in self._rules:
            if rule.is_expired:
                continue
            if rule.agent_id == agent_id and rule.target_agent_id == target_agent_id:
                if level_order.get(rule.level, 0) >= required_val:
                    return True

        target_teams = self._get_teams(target_agent_id)
        agent_teams = self._get_teams(agent_id)
        shared_teams = target_teams & agent_teams
        if shared_teams:
            for rule in self._rules:
                if rule.is_expired:
                    continue
                if (rule.scope == MemoryScope.TEAM
                        and rule.agent_id in shared_teams
                        and level_order.get(rule.level, 0) >= required_val):
                    return True

        return False

    def get_accessible_agents(self, agent_id: str) -> list[str]:
        """List all agent IDs whose memories agent_id can access."""
        accessible = {agent_id}
        for rule in self._rules:
            if rule.is_expired:
                continue
            if rule.agent_id == agent_id and rule.level != AccessLevel.NONE:
                accessible.add(rule.target_agent_id)
        return list(accessible)

    def get_memory_filter(self, agent_id: str, target_agent_id: str) -> dict | None:
        """Get the memory-type filter for a specific access grant."""
        for rule in self._rules:
            if rule.is_expired:
                continue
            if rule.agent_id == agent_id and rule.target_agent_id == target_agent_id:
                return rule.memory_filter
        return None

    # ── Team management ──────────────────────────────────────────────

    def create_team(self, team_id: str, members: list[str]) -> None:
        self._teams[team_id] = set(members)

    def add_to_team(self, team_id: str, agent_id: str) -> None:
        self._teams[team_id].add(agent_id)

    def remove_from_team(self, team_id: str, agent_id: str) -> None:
        self._teams[team_id].discard(agent_id)

    def _get_teams(self, agent_id: str) -> set[str]:
        return {team_id for team_id, members in self._teams.items() if agent_id in members}

    def grant_team(
        self,
        team_id: str,
        level: AccessLevel = AccessLevel.READ,
    ) -> None:
        """Grant all team members mutual access at the specified level."""
        members = self._teams.get(team_id, set())
        for a in members:
            for b in members:
                if a != b:
                    self.grant(a, b, level=level, scope=MemoryScope.TEAM)

    # ── Cleanup ──────────────────────────────────────────────────────

    def prune_expired(self) -> int:
        before = len(self._rules)
        self._rules = [r for r in self._rules if not r.is_expired]
        return before - len(self._rules)

    def stats(self) -> dict:
        active = [r for r in self._rules if not r.is_expired]
        return {
            "total_rules": len(self._rules),
            "active_rules": len(active),
            "teams": {k: len(v) for k, v in self._teams.items()},
        }
