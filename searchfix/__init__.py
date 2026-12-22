"""Reversible search corrections. Start with SearchFix.from_pretrained(retrieve)."""

from importlib import import_module

from searchfix.api import SearchFix
from searchfix.fix.rules import Conflict, StaleResult
from searchfix.fix.workspace import Workspace

# Keep optional ranking components out of the basic editor and CLI import path.
_LAZY = {
    "IndividualSpace": "personalize.model",
    "Batch": "fix.editor",
    "Edit": "fix.editor",
    "Result": "fix.editor",
    "PairEditor": "fix.editor",
    "PersonalProfile": "personalize.profile",
    "IndividualProfile": "personalize.profile",
    "SearchModel": "generalize.model",
    "cross_encoder": "generalize.transfer",
    "llm_judge": "generalize.transfer",
    "EditableEncoder": "update_model.encoder",
    "SubspaceEncoder": "update_model.subspace",
    "CollaborativeProfile": "personalize.profile",
    "CollaborativeSpace": "personalize.model",
    "OnePassRanker": "update_model.ranking",
    "PairEncoder": "update_model.ranking",
    "Transfer": "generalize.ranking",
    "guarded": "generalize.ranking",
    "reason_extractor": "generalize.extraction",
    "rerank_budget": "generalize.ranking",
}


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(name)
    module = import_module(f".{_LAZY[name]}", __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


__all__ = [
    "SearchFix",
    "Workspace",
    "Conflict",
    "StaleResult",
    *_LAZY,
]
