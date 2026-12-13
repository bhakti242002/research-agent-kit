"""Tools: plain Python functions whose signatures become JSON schemas.

Type hints and defaults define the arguments, the docstring becomes the
description, and pydantic validates every call before the function runs, so a
model that sends bad arguments gets a clear error back instead of a crash.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

from pydantic import BaseModel, ConfigDict, create_model


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]

    def schema(self) -> dict:
        params = self.args_model.model_json_schema()
        params.pop("title", None)
        for prop in params.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }

    def run(self, arguments: dict[str, Any]) -> Any:
        parsed = self.args_model.model_validate(arguments or {})
        return self.fn(**{k: getattr(parsed, k) for k in type(parsed).model_fields})


def make_tool(fn: Callable[..., Any], name: str | None = None, description: str | None = None) -> Tool:
    """Build a Tool from a function (or bound method)."""
    sig = inspect.signature(fn)
    hints = get_type_hints(fn, include_extras=True)  # keep Annotated[..., Field(...)] constraints
    fields: dict[str, Any] = {}
    for pname, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"{fn.__name__}: tools cannot take *args or **kwargs")
        annotation = hints.get(pname, Any)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (annotation, default)
    args_model = create_model(
        f"{fn.__name__}_args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )
    doc = inspect.getdoc(fn) or ""
    return Tool(name=name or fn.__name__, description=description or doc, fn=fn, args_model=args_model)


class ToolRegistry:
    """A named set of tools the agent may call."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None):
        """Register a function. Works as ``@registry.register`` or ``registry.register(fn)``."""

        def deco(f: Callable[..., Any]) -> Callable[..., Any]:
            tool = make_tool(f, name, description)
            if tool.name in self._tools:
                raise ValueError(f"Tool '{tool.name}' is already registered")
            self._tools[tool.name] = tool
            return f

        return deco(fn) if fn is not None else deco

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)
