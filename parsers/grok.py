"""Grok (xAI) export parser.

Format (verified against exports/grok, 2026-09-13):
  - The xAI zip ships export_data/<user-id>/prod-grok-backend.json (one file per
    user account) with top-level keys conversations[] (the chats), projects[],
    tasks[], media_posts[]. A flat top-level prod-grok-backend.json is also
    accepted for backwards compatibility.
  - conversations[] is a list of wrappers: {conversation:{...}, responses:[...]}.
  - conversation: {id (uuid), title, create_time, modify_time (ISO RFC3339),
                   starred, leaf_response_id, ...} — leaf/children pointers are
                   sparse in this export, so the authoritative thread order is
                   simply the responses array (verified chronologically sorted).
  - responses[] each wrapped as {response:{...}, share_link?:{...}}.
  - response: {_id, message (rendered markdown — always a str), sender
               'human'|'assistant'|'ASSISTANT', create_time (Mongo extended
               JSON: {"$date":{"$numberLong":"<ms>"}}), model ('grok-3',
               'grok-4-auto', ...), parent_response_id, ...}
  - Reasoning: response.thinking_trace is prose for non-tool cases but is an
    <xai:tool_usage_card> XML dump when tools ran; steps[].tagged_text.summary
    carries prose step summaries. Both feed the reasoning accordion.
  - Web use: web_search_results[] {url,title,preview,...} = search hits;
    cited_web_search_results[] = the cited pages; card_attachments_json[] is a
    list of JSON-stringified cards (type render_inline_citation =
    citation_card with url) hanging off the final message.
  - Assets: response.file_attachments[] = uuids of uploaded files stored under
    export_data/<user>/prod-mc-asset-server/<uuid>/content (no extension).
    Attachments render as chips pointing at /asset/grok/<uuid>.
"""
import glob
import json
import os
import re

from .base import truncate, utc_ts

SERVICE = "grok"

_WORD_WS_RE = re.compile(r"\n{3,}")
_MAIN_JSON = "prod-grok-backend.json"          # the one file that has everything
_ASSET_SERVER = "prod-mc-asset-server"         # <asset-server>/<uuid>/content


def _backend_paths(grok_dir):
    """All prod-grok-backend.json files under this export.

    The xAI zip lays the export out as export_data/<user-id>/prod-grok-backend.json
    (asset server is the sibling prod-mc-asset-server/<uuid>/content). A top-level
    flat layout is also accepted for backwards compatibility.
    """
    paths = sorted(glob.glob(os.path.join(grok_dir, "export_data", "*", _MAIN_JSON)))
    flat = os.path.join(grok_dir, _MAIN_JSON)
    if flat not in paths and os.path.isfile(flat):
        paths.append(flat)
    return paths


def asset_dir(grok_dir):
    """Directory holding <uuid>/content folders for /asset/grok/<uuid>.

    The asset server sits next to each backend file (export_data/<user>/prod-mc-asset-server).
    A flat-layout fallback keeps old exports working.
    """
    for fp in _backend_paths(grok_dir):
        server = os.path.join(os.path.dirname(fp), _ASSET_SERVER)
        if os.path.isdir(server):
            return server
    flat = os.path.join(grok_dir, os.path.join("prod-mc-asset-server", "_"))
    return flat if os.path.isdir(flat) else None


def load_raw(grok_dir):
    """Load the conversations array from every prod-grok-backend.json."""
    convos = []
    for fp in _backend_paths(grok_dir):
        try:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(data, dict):
            data = data.get("conversations") or []
        if isinstance(data, list):
            convos.extend(data)
    return convos


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #

def normalize_conv(wrapper):
    """Normalize one {conversation, responses} wrapper to the unified schema."""
    conv = wrapper.get("conversation") or {}
    raw = _ordered(wrapper.get("responses") or [])
    messages = [c for c in (_card(r) for r in raw) if c]

    if not messages:
        return None

    created = utc_ts(conv.get("create_time"))
    updated = utc_ts(conv.get("modify_time")) or created
    title = (conv.get("title") or "").strip() or "(untitled)"

    preview = _preview(messages)
    if title == "(untitled)":
        title = preview and truncate(preview, 60) or "(untitled)"

    # The conversation's model = the last assistant message's model.
    model = None
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("model"):
            model = m["model"]
            break

    return {
        "id": str(conv.get("id") or ""),
        "service": SERVICE,
        "title": title,
        "created_at": created,
        "updated_at": updated,
        "model": model,
        "msg_count": len(messages),
        "preview": preview,
        "archived": False,
        "starred": bool(conv.get("starred")),
        "messages": messages,
    }


def _ordered(responses):
    """Unwrap the {response, share_link} wrappers and sort chronologically.

    The responses array in this export is already chronologically sorted and
    the parent/children pointers are sparse, so a timestamp sort reproduces the
    thread (same approach claude.py uses for chat_messages).
    """
    items = []
    for rw in responses:
        if isinstance(rw, dict) and isinstance(rw.get("response"), dict):
            items.append(rw["response"])
    return sorted(items, key=lambda r: (_raw_ms(r), _rid(r)))


def _raw_ms(r):
    c = r.get("create_time")
    if not isinstance(c, dict):
        return 0
    d = c.get("$date") or {}
    v = d.get("$numberLong") if isinstance(d, dict) else None
    if v is None and isinstance(d, dict):
        v = d.get("$numberInt")
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _rid(r):
    return r.get("_id") or ""


def _card(r):
    """Build a normalized message card from a raw response dict."""
    sender = r.get("sender") or "assistant"
    role = "user" if str(sender).lower() == "human" else "assistant"
    content = _clean_text(r.get("message"))
    attachments = _attachments(r)

    card = {
        "role": role,
        "content": content,
        "time": None if not _raw_ms(r) else _raw_ms(r) / 1000.0,
        "model": _model_for(r),
        "kind": "text",
        "thoughts": _thinking(r),
        "recap": None,
        "audio_transcript": None,
        "images": [],
        "attachments": attachments,
        "citations": _citations(r),
        "search_results": _search_results(r),
    }
    # Drop cards with nothing to show (blank tool echoes with no reasoning).
    empty = not (content or attachments or card["thoughts"] or
                 card["citations"] or card["search_results"])
    return None if empty else card


def _clean_text(text):
    """Normalize whitespace; grok messages carry no placeholder fences."""
    if not isinstance(text, str):
        return ""
    return _WORD_WS_RE.sub("\n\n", text).strip()


def _thinking(r):
    """Reasoning prose off thinking_trace (non-tool cases) + step summaries."""
    parts = []

    trace = r.get("thinking_trace")
    if isinstance(trace, str) and trace.strip():
        t = trace.strip()
        if "<xai:" not in t:          # plain prose; XML tool cards are noise
            parts.append(t)

    for st in (r.get("steps") or []):
        if not isinstance(st, dict):
            continue
        body = (st.get("tagged_text") or {}).get("summary")
        if isinstance(body, str) and body.strip():
            parts.append(body.strip())

    if not parts:
        return None
    return "\n\n".join(parts)


def _attachments(r):
    """Map file_attachments uuids to chips served from prod-mc-asset-server.

    The content files carry no extension, so MIME is sniffed at serve time;
    the chip links to /asset/grok/<uuid> and shows a short id.
    """
    out = []
    for uid in r.get("file_attachments") or []:
        if not isinstance(uid, str) or not uid:
            continue
        out.append({
            "name": uid[:12],
            "mime": "application/octet-stream",
            "src": f"/asset/{SERVICE}/{uid}",
            "size": None,
        })
    return out


def _citations(r):
    """Collect cited pages: cited_web_search_results + inline citation cards."""
    out = []
    seen = set()
    for hit in r.get("cited_web_search_results") or []:
        if not isinstance(hit, dict):
            continue
        url = hit.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({
            "title": hit.get("title") or url,
            "url": url,
            "snippet": hit.get("preview"),
        })
    for raw in r.get("card_attachments_json") or []:
        if not isinstance(raw, str):
            continue
        try:
            card = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(card, dict):
            continue
        if card.get("type") != "render_inline_citation":
            continue
        url = card.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({"title": url, "url": url, "snippet": None})
    return out


def _search_results(r):
    """Collect web_search_results[] hits into search-result cards."""
    out = []
    seen = set()
    for hit in r.get("web_search_results") or []:
        if not isinstance(hit, dict):
            continue
        url = hit.get("url")
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({
            "title": hit.get("title") or url,
            "url": url,
            "snippet": hit.get("preview"),
        })
    return out


def _model_for(r):
    """Response model field, falling back to the request metadata."""
    m = r.get("model")
    if isinstance(m, str) and m.strip():
        return m.strip()
    meta = r.get("metadata") or {}
    if isinstance(meta, dict):
        req = meta.get("requestModelDetails") or {}
        if isinstance(req, dict) and req.get("modelId"):
            return str(req["modelId"])
        req = meta.get("request_metadata") or {}
        if isinstance(req, dict) and req.get("model"):
            return str(req["model"])
    return None


def _preview(messages):
    for m in messages:
        if m.get("role") == "user" and m.get("content"):
            return truncate(m["content"], 140)
    for m in messages:
        if m.get("content"):
            return truncate(m["content"], 140)
    return ""