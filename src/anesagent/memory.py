"""Small helpers for shared blackboard memory."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict


class SharedBlackboard(dict):
    """Dict-like blackboard with explicit merge semantics for graph nodes."""

    def merged(self, **updates: Any) -> "SharedBlackboard":
        next_board: Dict[str, Any] = deepcopy(dict(self))
        next_board.update(updates)
        return SharedBlackboard(next_board)
