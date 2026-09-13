"""Tests for parsers/grok.py against the current exports/grok data.

The test derives expectations from the raw export JSON (a true round-trip
check) AND pins the current baseline counts so a regression in the parser or
a big change in the export shows up clearly.
"""
import json
import os
import unittest

from parsers import grok as grok_mod

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROK_DIR = os.path.join(REPO, "exports", "grok")
# Paths are derived from the parser so this test tracks the export layout
# (export_data/<user>/prod-grok-backend.json + sibling asset server).
_BACKEND_PATHS = grok_mod._backend_paths(GROK_DIR)
JSON_PATH = _BACKEND_PATHS[0]
ASSET_ROOT = grok_mod.asset_dir(GROK_DIR)

BASELINE = {
    "conversations": 28,
    "messages": 500,
    "users": 247,
    "assistants": 253,
    "asset_refs": 16,
}


def _raw():
    with open(JSON_PATH, encoding="utf-8") as f:
        return json.load(f)["conversations"]


class TestGrokParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = _raw()
        cls.norm = [n for r in cls.raw if (n := grok_mod.normalize_conv(r))]
        cls.by_id = {n["id"]: n for n in cls.norm}

    # ------------------------------------------------------------- plumbing
    def test_raw_load_count(self):
        raw = grok_mod.load_raw(GROK_DIR)
        self.assertEqual(len(raw), BASELINE["conversations"])

    def test_every_raw_conversation_normalizes(self):
        self.assertEqual(len(self.norm), len(self.raw))
        self.assertEqual(len(self.norm), BASELINE["conversations"])

    def test_all_source_messages_present(self):
        # Every raw response with usable content must end up in a card.
        total = sum(len(r["responses"]) for r in self.raw)
        shown = sum(len(n["messages"]) for n in self.norm)
        self.assertEqual(shown, total)
        self.assertEqual(shown, BASELINE["messages"])

    def test_role_counts(self):
        counts = {"user": 0, "assistant": 0}
        for n in self.norm:
            for m in n["messages"]:
                counts[m["role"]] += 1
        self.assertEqual(counts["user"], BASELINE["users"])
        self.assertEqual(counts["assistant"], BASELINE["assistants"])

    # ----------------------------------------------------------- schema
    def test_unified_schema_fields(self):
        for n in self.norm:
            for key in ("id", "service", "title", "created_at", "updated_at",
                        "model", "msg_count", "preview", "archived", "starred", "messages"):
                self.assertIn(key, n, n.get("title"))
            self.assertEqual(n["service"], "grok")
            self.assertTrue(n["id"])
            self.assertEqual(n["msg_count"], len(n["messages"]))
            # timestamps must be unix-UTC floats
            for ts in (n["created_at"], n["updated_at"]):
                if ts is not None:
                    self.assertIsInstance(ts, float)

    def test_chronological_messages(self):
        for n in self.norm:
            times = [m["time"] for m in n["messages"]]
            self.assertEqual(times, sorted(times), n["title"])

    def test_message_card_schema(self):
        for n in self.norm:
            for m in n["messages"]:
                self.assertIn(m["role"], ("user", "assistant"))
                for key in ("content", "model", "kind", "thoughts", "recap",
                            "audio_transcript", "images", "attachments",
                            "citations", "search_results"):
                    self.assertIn(key, m)
                if m["role"] == "assistant":
                    self.assertTrue(m["content"] or m["thoughts"],
                                    "assistant card with nothing to show in %s" % n["title"])

    def test_known_conversation_present(self):
        # The biggest chat round-trips with its full thread intact.
        big = max(self.norm, key=lambda n: n["msg_count"])
        self.assertGreaterEqual(big["msg_count"], 100)
        # First assistant turn of a big thread renders real feedback prose.
        texts = " ".join(m["content"] for m in big["messages"])
        self.assertIn("**.", texts)  # contains markdown emphasis feedback

    # ------------------------------------------------------- rich content
    def test_reasoning_extracted(self):
        # Grok keeps reasoning in thinking_trace (prose) and steps summaries.
        with_thoughts = [m for n in self.norm for m in n["messages"] if m["thoughts"]]
        self.assertGreaterEqual(len(with_thoughts), 80)
        sample = next(m["thoughts"] for m in with_thoughts if "summary" in (m["thoughts"] or "") or "- " in (m["thoughts"] or ""))
        # must be prose, not <xai:> tool XML noise
        self.assertNotIn("<xai:", sample)

    def test_search_results_and_citations(self):
        with_search = [m for n in self.norm for m in n["messages"] if m["search_results"]]
        self.assertGreaterEqual(len(with_search), 30)
        urls = [c["url"] for m in with_search for c in m["search_results"]]
        self.assertTrue(all(u.startswith("http") for u in urls))
        with_cites = [m for n in self.norm for m in n["messages"] if m["citations"]]
        self.assertGreaterEqual(len(with_cites), 1)

    def test_attachments_map_to_on_disk_assets(self):
        refs = [m["attachments"] for n in self.norm for m in n["messages"] if m["attachments"]]
        total = sum(len(a) for a in refs)
        self.assertEqual(total, BASELINE["asset_refs"])
        for atts in refs:
            for a in atts:
                uid = a["src"].rsplit("/", 1)[-1]
                fp = os.path.join(ASSET_ROOT, uid, "content")
                self.assertTrue(os.path.isfile(fp), "missing asset file %s" % fp)
                self.assertEqual(len(uid), 36)

    # -------------------------------------------------------------- integration
    def test_load_all_includes_grok(self):
        import parsers
        data = parsers.load_all(os.path.join(REPO, "exports"))
        svc = next(s for s in data["services"] if s["service"] == "grok")
        self.assertEqual(svc["count"], BASELINE["conversations"])
        self.assertEqual(svc["label"], "Grok")
        self.assertIsNotNone(svc["first_ts"])
        self.assertIsNotNone(svc["last_ts"])
        keys = [k for k in data["conversations"]
                if data["conversations"][k]["service"] == "grok"]
        self.assertEqual(len(keys), BASELINE["conversations"])

    def test_asset_route(self):
        import app as flask_app
        with flask_app.app.test_client() as cli:
            uid = next(iter(
                m["attachments"][0]["src"].rsplit("/", 1)[-1]
                for n in self.norm for m in n["messages"] if m["attachments"]
            ))
            r = cli.get("/asset/grok/%s" % uid)
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.data)
            # traversal attempts are rejected outright
            self.assertEqual(cli.get("/asset/grok/../app.py").status_code, 400)
            self.assertEqual(cli.get("/asset/grok/x" * 36).status_code, 400)
            self.assertEqual(cli.get("/asset/grok/0f555779").status_code, 400)  # too short


if __name__ == "__main__":
    unittest.main()