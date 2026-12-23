"""Normalize ATS payloads into QuestionNode tuples; optional live MCP fetch."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

FieldType = Literal[
    "text", "textarea", "select", "radio", "checkbox", "url", "email", "number"
]
Path = tuple[str | int, ...]
Span = tuple[int, int]


@dataclass(frozen=True)
class QuestionNode:
    id: str
    label: str
    field_type: FieldType
    required: bool
    options: tuple[str, ...]
    raw_span: tuple[int, int]
    canonical_slot: str | None = None


# Unknown vendor types map to "textarea", the most restrictive type in the gate.
_TYPES: dict[str, FieldType] = {
    "text": "text", "input_text": "text", "string": "text", "short_text": "text",
    "free_text": "text", "textarea": "textarea", "longtext": "textarea",
    "long_text": "textarea", "paragraph": "textarea",
    "select": "select", "dropdown": "select", "valueselect": "select",
    "multi_value_single_select": "select",
    "radio": "radio", "multiple-choice": "radio", "multiple_choice": "radio",
    "boolean": "radio",
    "checkbox": "checkbox", "multiple-select": "checkbox",
    "multivalueselect": "checkbox", "multi_value_multi_select": "checkbox",
    "url": "url", "sociallink": "url", "email": "email", "number": "number",
}

# Exact ids and exact whole labels only. Never substring matches.
_SLOT_IDS = {
    "email": "email", "_systemfield_email": "email",
    "github_url": "github_url", "urls[GitHub]": "github_url",
}
_SLOT_LABELS = {
    "email": "email", "email address": "email",
    "github": "github_url", "github url": "github_url",
    "github profile": "github_url", "github profile url": "github_url",
}
_SLOT_TYPES = {"email": {"email", "text"}, "github_url": {"url", "text"}}


def canonical_json(payload: object) -> str:
    """Canonical form. ensure_ascii=False keeps non-ASCII labels sliceable."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _serialize(value: object, path: Path, start: int, spans: dict[Path, Span]) -> str:
    """Produce canonical_json(value) while recording each string's content span."""
    if isinstance(value, dict):
        out = "{"
        for i, key in enumerate(sorted(value)):
            if not isinstance(key, str):
                raise ValueError("payload object keys must be strings")
            out += ("," if i else "") + canonical_json(key) + ":"
            out += _serialize(value[key], path + (key,), start + len(out), spans)
        return out + "}"
    if isinstance(value, (list, tuple)):
        out = "["
        for i, item in enumerate(value):
            out += "," if i else ""
            out += _serialize(item, path + (i,), start + len(out), spans)
        return out + "]"
    out = canonical_json(value)
    if isinstance(value, str):
        spans[path] = (start + 1, start + len(out) - 1)
    return out


# Each extractor yields:
# (label_path, label, id, vendor_type, required, raw_options, option_label_key)
Row = tuple[Path, object, object, object, object, object, str]


def _ashby(p: dict) -> Iterator[Row]:
    for s, section in enumerate(p["applicationForm"]["sections"]):
        for e, entry in enumerate(section["fieldEntries"]):
            f = entry["field"]
            path = ("applicationForm", "sections", s, "fieldEntries", e, "field", "title")
            yield (path, f["title"], f["path"], f["type"], entry.get("isRequired"),
                   f.get("selectableValues"), "label")


def _lever(p: dict) -> Iterator[Row]:
    for g, group in enumerate(p["customQuestions"]):
        for i, f in enumerate(group["fields"]):
            yield (("customQuestions", g, "fields", i, "text"), f["text"], f["id"],
                   f["type"], f.get("required"), f.get("options"), "text")


def _greenhouse(p: dict) -> Iterator[Row]:
    for i, q in enumerate(p["questions"]):
        f = q["fields"][0]
        yield (("questions", i, "label"), q["label"], f["name"], f["type"],
               q.get("required"), f.get("values"), "label")


def _flat(root: str, label: str, ident: str, kind: str, required: str,
          options: str, option_label: str):
    def extract(p: dict) -> Iterator[Row]:
        for i, f in enumerate(p[root]):
            yield ((root, i, label), f[label], f[ident], f[kind], f.get(required),
                   f.get(options), option_label)
    return extract


_workable_questions = _flat("questions", "body", "id", "type", "required", "choices", "body")
_workable_fields = _flat("form_fields", "label", "key", "type", "required", "choices", "body")
_personio = _flat("application_questions", "label", "attribute_id", "type",
                  "is_required", "options", "label")
_rippling = _flat("formFields", "title", "oid", "fieldType", "required", "choices", "label")


def _detect(p: dict):
    if "applicationForm" in p:
        return _ashby
    if "customQuestions" in p:
        return _lever
    if "application_questions" in p:
        return _personio
    if "formFields" in p:
        return _rippling
    if "form_fields" in p:
        return _workable_fields
    if "questions" in p:
        items = p["questions"]
        return _workable_questions if items and "body" in items[0] else _greenhouse
    raise ValueError(f"unrecognized ATS payload; top-level keys: {sorted(p)}")


def normalize(payload: dict[str, object]) -> tuple[QuestionNode, ...]:
    """Normalize one payload. raw_span indexes into canonical_json(payload).

    The span covers the label's JSON string body. It equals the label exactly
    unless the label holds a quote, backslash or control character, which JSON
    must escape; decoding the slice as a JSON string then recovers the label.
    """
    extract = _detect(payload)
    spans: dict[Path, Span] = {}
    _serialize(payload, (), 0, spans)
    nodes: list[QuestionNode] = []
    try:
        for path, label, ident, vendor_type, required, raw_options, key in extract(payload):
            if not isinstance(label, str):
                raise ValueError(f"label at {path} is not a string")
            field_type = _TYPES.get(str(vendor_type).lower(), "textarea")
            options = tuple(
                str(o[key]) if isinstance(o, dict) else str(o) for o in raw_options or ()
            )
            slot = _SLOT_IDS.get(str(ident)) or _SLOT_LABELS.get(label.strip().lower())
            if slot and field_type not in _SLOT_TYPES[slot]:
                slot = None
            nodes.append(QuestionNode(str(ident), label, field_type, required is True,
                                      options, spans[path], slot))
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"malformed ATS payload: {exc!r}") from exc
    return tuple(nodes)


def _decode_rpc(body: str, content_type: str) -> dict:
    """Decode a Streamable HTTP reply: plain JSON or a server-sent event stream."""
    if "text/event-stream" not in content_type:
        return json.loads(body)
    data: list[str] = []
    for line in body.splitlines() + [""]:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            message = json.loads("\n".join(data))
            if "result" in message or "error" in message:
                return message
            data = []
    raise ValueError("event stream ended without a JSON-RPC response")


def fetch_public_listing(
    tool_name: str,
    arguments: dict[str, object],
    endpoint: str = "https://mcp.getclera.com",
    timeout: float = 8.0,
) -> dict[str, object]:
    """Call a public, read-only Clera MCP tool with JSON-RPC tools/call."""
    if tool_name not in ("searchPublicJobs", "readJobListing"):
        raise ValueError(f"unsupported tool: {tool_name}")
    request = urllib.request.Request(
        endpoint,
        data=json.dumps({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2025-06-18",
            "User-Agent": "clera-autopilot-gate/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        message = _decode_rpc(response.read().decode("utf-8"),
                              response.headers.get("Content-Type", ""))
    if "error" in message:
        raise RuntimeError(f"MCP error: {message['error']}")
    result = message.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("MCP reply has no result object")
    texts = [c["text"] for c in result.get("content", []) if c.get("type") == "text"]
    if result.get("isError"):
        raise RuntimeError(f"MCP tool error: {' '.join(texts)}")
    if isinstance(result.get("structuredContent"), dict):
        return result["structuredContent"]
    try:
        decoded = json.loads("".join(texts))
    except json.JSONDecodeError:
        return {"text": "\n".join(texts)}
    return decoded if isinstance(decoded, dict) else {"data": decoded}
