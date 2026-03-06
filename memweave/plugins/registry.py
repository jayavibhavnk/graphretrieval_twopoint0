"""
Plugin registry for MemWeave.

Provides a decorator-based system for extending MemWeave with custom:
- Retrieval strategies
- Storage backends
- Embedding providers
- Memory extractors
- Consolidation policies
- Event handlers
"""

from __future__ import annotations

from typing import Any, Callable, Type


_REGISTRY: dict[str, dict[str, Any]] = {
    "retrieval": {},
    "storage": {},
    "embedding": {},
    "extractor": {},
    "consolidation": {},
    "event_handler": {},
}


def register(category: str, name: str):
    """Decorator to register a plugin class or function."""
    def decorator(cls_or_fn):
        if category not in _REGISTRY:
            _REGISTRY[category] = {}
        _REGISTRY[category][name] = cls_or_fn
        return cls_or_fn
    return decorator


def get_plugin(category: str, name: str) -> Any:
    return _REGISTRY.get(category, {}).get(name)


def list_plugins(category: str | None = None) -> dict:
    if category:
        return {category: list(_REGISTRY.get(category, {}).keys())}
    return {cat: list(plugins.keys()) for cat, plugins in _REGISTRY.items()}


class MemWeavePlugin:
    """Base class for structured plugins."""

    name: str = "unnamed"
    version: str = "0.1.0"

    def on_register(self, fabric) -> None:
        """Called when the plugin is registered with a MemoryFabric."""
        pass

    def on_memory_add(self, node) -> None:
        """Hook called after a memory is added."""
        pass

    def on_memory_recall(self, query: str, results: list) -> list:
        """Hook called after retrieval, can modify results."""
        return results

    def on_consolidation(self, result) -> None:
        """Hook called after a consolidation cycle."""
        pass
