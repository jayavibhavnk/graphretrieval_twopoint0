"""
Memory extraction from conversations and text.

Two modes:
1. **Rule-based** (local, no LLM): extracts entities, facts, and
   temporal markers using pattern matching.
2. **LLM-based** (optional): uses an LLM to extract structured memories
   from conversation history, inspired by mem0's extraction pipeline.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from memweave.core.types import MemoryNode, MemoryType, MemoryScope, MemoryTier


@dataclass
class ExtractionResult:
    memories: list[MemoryNode]
    entities: list[str]
    raw_facts: list[str]


# ── Pattern-based entity/fact extraction (no LLM needed) ────────────

_NAME_PATTERNS = [
    re.compile(r"(?:my name is|i'm|i am|call me)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I),
    re.compile(r"(?:name|called)\s*[:=]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", re.I),
]

_PREFERENCE_PATTERNS = [
    re.compile(r"i (?:like|love|prefer|enjoy|use|want)\s+(.+?)(?:\.|,|$)", re.I),
    re.compile(r"my (?:favorite|preferred)\s+\w+\s+(?:is|are)\s+(.+?)(?:\.|,|$)", re.I),
]

_FACT_PATTERNS = [
    re.compile(r"i (?:work|worked) (?:at|for)\s+(.+?)(?:\.|,|$)", re.I),
    re.compile(r"i (?:live|lived) (?:in|at)\s+(.+?)(?:\.|,|$)", re.I),
    re.compile(r"i (?:am|'m) (?:a|an)\s+(.+?)(?:\.|,|$)", re.I),
    re.compile(r"(?:the|our) (?:deadline|due date) (?:is|was)\s+(.+?)(?:\.|,|$)", re.I),
    re.compile(r"(?:project|task|goal) (?:is|was|involves)\s+(.+?)(?:\.|,|$)", re.I),
]

_ENTITY_PATTERN = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")

_TEMPORAL_PATTERNS = [
    re.compile(r"(yesterday|today|tomorrow|last week|next week|last month|next month)", re.I),
    re.compile(r"(on\s+\w+day|in\s+(?:January|February|March|April|May|June|July|August|September|October|November|December))", re.I),
    re.compile(r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})", re.I),
]


class LocalExtractor:
    """Pattern-based memory extraction — works without any LLM."""

    def extract_from_text(
        self,
        text: str,
        agent_id: str = "",
        scope: MemoryScope = MemoryScope.PRIVATE,
    ) -> ExtractionResult:
        memories = []
        entities = []
        raw_facts = []

        for pattern in _NAME_PATTERNS:
            for match in pattern.finditer(text):
                name = match.group(1).strip()
                entities.append(name)
                mem = MemoryNode(
                    content=f"Name: {name}",
                    memory_type=MemoryType.SEMANTIC,
                    tier=MemoryTier.LONG_TERM,
                    scope=scope,
                    agent_id=agent_id,
                    importance=0.8,
                    entities=[name],
                )
                memories.append(mem)

        for pattern in _PREFERENCE_PATTERNS:
            for match in pattern.finditer(text):
                pref = match.group(1).strip()
                raw_facts.append(f"Preference: {pref}")
                mem = MemoryNode(
                    content=f"Preference: {pref}",
                    memory_type=MemoryType.SEMANTIC,
                    tier=MemoryTier.SHORT_TERM,
                    scope=scope,
                    agent_id=agent_id,
                    importance=0.6,
                )
                memories.append(mem)

        for pattern in _FACT_PATTERNS:
            for match in pattern.finditer(text):
                fact = match.group(0).strip()
                raw_facts.append(fact)
                mem = MemoryNode(
                    content=fact,
                    memory_type=MemoryType.SEMANTIC,
                    tier=MemoryTier.SHORT_TERM,
                    scope=scope,
                    agent_id=agent_id,
                    importance=0.5,
                )
                memories.append(mem)

        for match in _ENTITY_PATTERN.finditer(text):
            ent = match.group(1)
            if len(ent) > 1 and ent.lower() not in {"the", "and", "but", "for", "are", "was", "not"}:
                entities.append(ent)

        entities = list(set(entities))
        return ExtractionResult(memories=memories, entities=entities, raw_facts=raw_facts)

    def extract_from_conversation(
        self,
        messages: list[dict[str, str]],
        agent_id: str = "",
        scope: MemoryScope = MemoryScope.PRIVATE,
    ) -> ExtractionResult:
        all_memories = []
        all_entities = []
        all_facts = []

        for msg in messages:
            content = msg.get("content", "")
            result = self.extract_from_text(content, agent_id, scope)
            all_memories.extend(result.memories)
            all_entities.extend(result.entities)
            all_facts.extend(result.raw_facts)

            if msg.get("role") == "user":
                episodic = MemoryNode(
                    content=content,
                    memory_type=MemoryType.EPISODIC,
                    tier=MemoryTier.SHORT_TERM,
                    scope=scope,
                    agent_id=agent_id,
                    importance=0.3,
                    entities=list(set(all_entities[-5:])),
                )
                all_memories.append(episodic)

        all_entities = list(set(all_entities))
        return ExtractionResult(memories=all_memories, entities=all_entities, raw_facts=all_facts)


class LLMExtractor:
    """
    LLM-based memory extraction — uses OpenAI (or compatible) to extract
    structured memories from text. Inspired by mem0's extraction pipeline.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        try:
            import openai
            self._client = openai.OpenAI()
        except ImportError:
            raise ImportError("Install openai: pip install openai")
        self._model = model

    _SYSTEM_PROMPT = """You are a memory extraction agent. Given a conversation or text,
extract discrete, atomic facts and memories. Return them as a JSON array where each item has:
- "content": the extracted fact (concise, self-contained)
- "memory_type": one of "EPISODIC", "SEMANTIC", "PROCEDURAL"
- "importance": float 0.0-1.0 (how important is this to remember?)
- "entities": list of named entities mentioned

Only extract genuinely useful information worth remembering long-term.
Do NOT extract generic greetings or filler. Return valid JSON only."""

    def extract_from_text(
        self,
        text: str,
        agent_id: str = "",
        scope: MemoryScope = MemoryScope.PRIVATE,
    ) -> ExtractionResult:
        import json as _json

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._SYSTEM_PROMPT},
                {"role": "user", "content": f"Extract memories from:\n\n{text}"},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or "[]"
        try:
            parsed = _json.loads(raw)
            items = parsed if isinstance(parsed, list) else parsed.get("memories", [])
        except _json.JSONDecodeError:
            items = []

        memories = []
        entities = []
        facts = []
        for item in items:
            content = item.get("content", "")
            if not content:
                continue
            mem_type = MemoryType[item.get("memory_type", "SEMANTIC")]
            imp = float(item.get("importance", 0.5))
            ents = item.get("entities", [])
            mem = MemoryNode(
                content=content,
                memory_type=mem_type,
                tier=MemoryTier.SHORT_TERM,
                scope=scope,
                agent_id=agent_id,
                importance=imp,
                entities=ents,
            )
            memories.append(mem)
            entities.extend(ents)
            facts.append(content)

        return ExtractionResult(memories=memories, entities=list(set(entities)), raw_facts=facts)

    def extract_from_conversation(
        self,
        messages: list[dict[str, str]],
        agent_id: str = "",
        scope: MemoryScope = MemoryScope.PRIVATE,
    ) -> ExtractionResult:
        combined = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in messages
        )
        return self.extract_from_text(combined, agent_id, scope)


def create_extractor(backend: str | None = None, **kwargs) -> LocalExtractor | LLMExtractor:
    if backend is None or backend == "local":
        return LocalExtractor()
    elif backend == "openai":
        return LLMExtractor(**kwargs)
    else:
        raise ValueError(f"Unknown extraction backend: {backend}")
