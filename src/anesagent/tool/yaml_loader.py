"""YAML loading with a small fallback parser for offline smoke tests.

PyYAML remains the preferred parser. The fallback only supports the YAML subset
used by the local AnesAgent rule and guideline files: mappings, lists, inline
lists, scalars, and simple folded/literal blocks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

try:  # pragma: no cover - depends on local environment
    import yaml as _pyyaml  # type: ignore
except Exception:  # pragma: no cover
    _pyyaml = None


def load_yaml_file(path: str | Path) -> Any:
    resolved = Path(path)
    text = resolved.read_text(encoding="utf-8-sig")
    if _pyyaml is not None:
        return _pyyaml.safe_load(text)
    return parse_simple_yaml(text)


def parse_simple_yaml(text: str) -> Any:
    lines = _prepare_lines(text)
    if not lines:
        return {}
    value, _ = _parse_block(lines, 0, lines[0][0])
    return value


def _prepare_lines(text: str) -> List[Tuple[int, str]]:
    prepared: List[Tuple[int, str]] = []
    for raw in text.splitlines():
        if raw.strip() == "" or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        prepared.append((indent, raw.strip()))
    return prepared


def _parse_block(lines: List[Tuple[int, str]], index: int, indent: int) -> Tuple[Any, int]:
    while index < len(lines) and lines[index][0] < indent:
        index += 1
    if index >= len(lines):
        return {}, index
    if lines[index][1].startswith("- "):
        return _parse_list(lines, index, lines[index][0])
    return _parse_mapping(lines, index, lines[index][0])


def _parse_list(lines: List[Tuple[int, str]], index: int, indent: int) -> Tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent != indent or not content.startswith("- "):
            break
        item_text = content[2:].strip()
        index += 1
        if not item_text:
            if index < len(lines) and lines[index][0] > current_indent:
                value, index = _parse_block(lines, index, lines[index][0])
            else:
                value = None
            items.append(value)
            continue
        if _looks_like_key_value(item_text):
            key, raw_value = _split_key_value(item_text)
            item: dict[str, Any] = {}
            if raw_value in {">", "|"}:
                item[key], index = _consume_block_scalar(lines, index, current_indent)
            elif raw_value == "":
                if index < len(lines) and lines[index][0] > current_indent:
                    item[key], index = _parse_block(lines, index, lines[index][0])
                else:
                    item[key] = {}
            else:
                item[key] = _parse_scalar(raw_value)
            if index < len(lines) and lines[index][0] > current_indent:
                extra, index = _parse_mapping(lines, index, lines[index][0])
                if isinstance(extra, dict):
                    item.update(extra)
            items.append(item)
        else:
            items.append(_parse_scalar(item_text))
    return items, index


def _parse_mapping(lines: List[Tuple[int, str]], index: int, indent: int) -> Tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        current_indent, content = lines[index]
        if current_indent < indent:
            break
        if current_indent != indent or content.startswith("- "):
            break
        if ":" not in content:
            index += 1
            continue
        key, raw_value = _split_key_value(content)
        index += 1
        if raw_value in {">", "|"}:
            result[key], index = _consume_block_scalar(lines, index, current_indent, literal=(raw_value == "|"))
        elif raw_value == "":
            if index < len(lines) and lines[index][0] > current_indent:
                result[key], index = _parse_block(lines, index, lines[index][0])
            else:
                result[key] = {}
        else:
            result[key] = _parse_scalar(raw_value)
    return result, index


def _consume_block_scalar(
    lines: List[Tuple[int, str]], index: int, parent_indent: int, literal: bool = False
) -> Tuple[str, int]:
    parts: list[str] = []
    while index < len(lines) and lines[index][0] > parent_indent:
        parts.append(lines[index][1])
        index += 1
    sep = "\n" if literal else " "
    return sep.join(parts).strip(), index


def _looks_like_key_value(text: str) -> bool:
    return ":" in text and not text.startswith(("'", '"'))


def _split_key_value(text: str) -> Tuple[str, str]:
    key, value = text.split(":", 1)
    return key.strip(), value.strip()


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value == "":
        return ""
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none", "~"}:
        return None
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    if (value.startswith("'") and value.endswith("'")) or (value.startswith('"') and value.endswith('"')):
        return value[1:-1]
    try:
        if any(ch in value for ch in (".", "e", "E")) and _numericish(value):
            return float(value)
        if _numericish(value):
            return int(value)
    except ValueError:
        pass
    return value


def _numericish(value: str) -> bool:
    stripped = value.strip()
    if stripped.startswith(("+", "-")):
        stripped = stripped[1:]
    return bool(stripped) and all(ch.isdigit() or ch in ".eE+-" for ch in stripped)
