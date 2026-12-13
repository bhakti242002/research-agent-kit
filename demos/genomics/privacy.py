"""Privacy guard: a policy layer between the tools and the model.

Tools are written to return aggregates, but the guard does not trust them. It
checks every output before the model sees it and blocks anything that looks
cell-level: cell identifiers, barcode-like strings, raw arrays, or long lists.
Groups smaller than ``min_group_size`` are reported as "<N" with no statistics.
"""

from __future__ import annotations

import re
from typing import Any

BARCODE_RE = re.compile(r"\b[ACGTN]{10,}(?:-\d+)?\b")
FORBIDDEN_KEYS = {"barcode", "barcodes", "cell", "cells", "cell_id", "cell_ids", "obs_names"}


class PrivacyViolation(Exception):
    pass


class PrivacyGuard:
    def __init__(self, min_group_size: int = 10, max_list_len: int = 100) -> None:
        self.min_group_size = min_group_size
        self.max_list_len = max_list_len
        self.checked = 0
        self.violations: list[dict[str, Any]] = []

    def is_small(self, n: int) -> bool:
        return n < self.min_group_size

    def suppress(self, n: int) -> int | str:
        """Report a group size, or "<N" for groups too small to report."""
        return int(n) if n >= self.min_group_size else f"<{self.min_group_size}"

    def problems(self, output: Any) -> list[str]:
        found: list[str] = []
        self._walk(output, "output", found)
        return found

    def check(self, tool_name: str, output: Any) -> Any:
        """Use as the agent's output guard. Returns the output or raises PrivacyViolation."""
        self.checked += 1
        found = self.problems(output)
        if found:
            self.violations.append({"tool": tool_name, "problems": found})
            raise PrivacyViolation("cell-level data cannot leave this machine (" + "; ".join(found[:3]) + ")")
        return output

    def _walk(self, obj: Any, path: str, found: list[str]) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key = str(k)
                if key.lower() in FORBIDDEN_KEYS and isinstance(v, (list, tuple, dict, str)):
                    found.append(f"{path}.{key} holds cell identifiers")  # a plain count like {"cells": 1107} is fine
                elif BARCODE_RE.search(key):
                    found.append(f"{path} has a key that looks like a cell barcode")
                self._walk(v, f"{path}.{key}", found)
        elif isinstance(obj, (list, tuple)):
            if len(obj) > self.max_list_len:
                found.append(f"{path} has {len(obj)} items (limit {self.max_list_len})")
            for i, v in enumerate(obj[: self.max_list_len]):
                self._walk(v, f"{path}[{i}]", found)
        elif isinstance(obj, str):
            if BARCODE_RE.search(obj):
                found.append(f"{path} looks like a cell barcode")
        elif hasattr(obj, "shape") and hasattr(obj, "dtype"):
            found.append(f"{path} is a raw array")
