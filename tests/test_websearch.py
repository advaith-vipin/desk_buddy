"""Web search via local SearXNG (http://localhost:8080)."""
import io
import json
import sys
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from desk_buddy.tools.websearch import SearxngSearch


def _resp(payload):
    m = Mock()
    m.read.return_value = json.dumps(payload).encode()
    m.__enter__ = Mock(return_value=m)
    m.__exit__ = Mock(return_value=False)
    return m


class TestSearxngClient:
    def test_search_parses_results(self):
        payload = {"results": [
            {"title": "T1", "content": "S1", "url": "http://x/1"},
            {"title": "T2", "content": "S2", "url": "http://x/2"},
            {"title": "T3", "content": "S3", "url": "http://x/3"},
            {"title": "T4", "content": "S4", "url": "http://x/4"},
        ]}
        client = SearxngSearch(base_url="http://localhost:8080", max_results=3)
        with patch("urllib.request.urlopen", return_value=_resp(payload)) as u:
            out = client.search("cats")
            assert u.called
            called_url = u.call_args[0][0].full_url
            assert "q=cats" in called_url and "format=json" in called_url
        assert out == [
            {"title": "T1", "snippet": "S1", "url": "http://x/1"},
            {"title": "T2", "snippet": "S2", "url": "http://x/2"},
            {"title": "T3", "snippet": "S3", "url": "http://x/3"},
        ]

    def test_search_failure_returns_none(self):
        client = SearxngSearch(base_url="http://localhost:8080")
        with patch("urllib.request.urlopen", side_effect=Exception("down")):
            assert client.search("cats") is None

    def test_empty_results_returns_none(self):
        client = SearxngSearch(base_url="http://localhost:8080")
        with patch("urllib.request.urlopen", return_value=_resp({"results": []})):
            assert client.search("cats") is None

    def test_empty_query_returns_none(self):
        client = SearxngSearch(base_url="http://localhost:8080")
        with patch("urllib.request.urlopen") as u:
            assert client.search("   ") is None
            assert not u.called

    def test_repeat_query_uses_cache(self):
        client = SearxngSearch(base_url="http://localhost:8080")
        payload = {"results": [{"title": "T", "content": "S", "url": "http://x"}]}
        with patch("urllib.request.urlopen", return_value=_resp(payload)) as u:
            assert client.search("cats") is not None
            assert client.search("  CATS  ") is not None  # normalized: same key
            assert u.call_count == 1

    def test_trailing_search_path_normalized(self):
        assert SearxngSearch(base_url="http://localhost:8080/search").base_url == \
            "http://localhost:8080"


class TestSearchRouting:
    def _buddy(self):
        from desk_buddy.db.reminders import RemindersDB
        from desk_buddy.main import DeskBuddy
        f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        path = f.name
        f.close()
        db = RemindersDB(path)
        with patch("desk_buddy.main.get_db", return_value=db), \
             patch("desk_buddy.main.get_scheduler", return_value=Mock()):
            from desk_buddy.db.handler import ReminderHandler
            h = ReminderHandler()
            h.db = db
            h.llm = Mock()
            h.llm.is_available.return_value = False
            with patch("desk_buddy.main.get_reminder_handler", return_value=h), \
                 patch("desk_buddy.main.get_llm") as ml:
                ml.return_value = Mock()
                b = DeskBuddy()
                b.db = db
                b.handler = h
        b.llm = Mock()
        b.llm.is_available.return_value = False
        b.search = SearxngSearch(base_url="http://localhost:8080")
        return b, path

    def test_trigger_detection(self):
        b, path = self._buddy()
        try:
            for cmd in ("search the web for cats",
                        "search the internet for cats",
                        "search online for cats",
                        "search for cats",
                        "search cats",
                        "web search for cats",
                        "run a web search for cats",
                        "look up the score",
                        "look it up",
                        "look on the web for cats",
                        "check the web for cats",
                        "check online for cats",
                        "find out who won",
                        "find online cheap flights",
                        "what does the web say about cats",
                        "google birthday of X"):
                assert b._is_search_command(cmd), cmd
            assert not b._is_search_command("search my reminders")
            assert not b._is_search_command("research cats")
            assert not b._is_search_command("what time is it")
            assert not b._is_search_command("remind me to call mom")
        finally:
            os.unlink(path)

    def test_query_extraction(self):
        b, path = self._buddy()
        try:
            assert b._extract_search_query("search the web for cats?") == "cats"
            assert b._extract_search_query("please look up the score") == "the score"
            assert b._extract_search_query("can you google birthday of X") == "birthday of X"
            assert b._extract_search_query("search the web for") == ""
            assert b._extract_search_query("find out who won last night") == "who won last night"
            assert b._extract_search_query("run a web search for cats") == "cats"
            assert b._extract_search_query("what does the web say about cats") == "cats"
            assert b._extract_search_query("search cats") == "cats"
            assert b._extract_search_query("hey desk buddy search cats") == "cats"
            assert b._extract_search_query("Hey Desk Buddy, Search The Web For Cats?") == "Cats"
        finally:
            os.unlink(path)

    def test_search_answer_without_llm(self):
        b, path = self._buddy()
        try:
            b.search.search = Mock(return_value=[
                {"title": "T", "snippet": "S" * 300, "url": "http://x"}])
            resp = b._process_text("search the web for cats")
            assert resp.startswith("T:") and "http" not in resp
        finally:
            os.unlink(path)

    def test_search_down_says_so(self):
        b, path = self._buddy()
        try:
            b.search.search = Mock(return_value=None)
            assert "couldn't reach" in b._process_text("look up cats").lower()
        finally:
            os.unlink(path)

    def test_search_with_llm_summarizes(self):
        b, path = self._buddy()
        try:
            b.search.search = Mock(return_value=[
                {"title": "T", "snippet": "S", "url": "http://x"}])
            b.llm.is_available.return_value = True
            b.llm.generate = Mock(return_value="Here's the short answer.")
            assert b._process_text("google cats") == "Here's the short answer."
        finally:
            os.unlink(path)

    def test_empty_query_asks(self):
        b, path = self._buddy()
        try:
            assert "what should i search" in b._process_text(
                "search the web for").lower()
        finally:
            os.unlink(path)


class TestWebToolRouting:
    def _buddy(self):
        from desk_buddy.db.reminders import RemindersDB
        from desk_buddy.main import DeskBuddy
        f = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        path = f.name
        f.close()
        db = RemindersDB(path)
        with patch("desk_buddy.main.get_db", return_value=db), \
             patch("desk_buddy.main.get_scheduler", return_value=Mock()):
            from desk_buddy.db.handler import ReminderHandler
            h = ReminderHandler()
            h.db = db
            h.llm = Mock()
            h.llm.is_available.return_value = False
            with patch("desk_buddy.main.get_reminder_handler", return_value=h), \
                 patch("desk_buddy.main.get_llm") as ml:
                ml.return_value = Mock()
                b = DeskBuddy()
                b.db = db
                b.handler = h
        b.llm = Mock()
        b.llm.is_available.return_value = True
        b.search = SearxngSearch(base_url="http://localhost:8080")
        return b, path

    def test_explicit_search_runs_web_tools_not_photos(self):
        from desk_buddy.tools.runner import ToolRunResult

        b, path = self._buddy()
        try:
            b.tool_runner = Mock()
            b.tool_runner.run.return_value = ToolRunResult(
                ok=True, text="Live answer.", used_tools=True,
                tool_names=["web_search"],
            )

            assert b._process_text("search the web for cats") == "Live answer."

            _, kwargs = b.tool_runner.run.call_args
            assert kwargs["include_web"] is True
            assert kwargs["include_photos"] is False
            assert "web_search" in kwargs["system_prompt"]
        finally:
            os.unlink(path)

    def test_current_fact_question_uses_web_tools(self):
        from desk_buddy.tools.runner import ToolRunResult

        b, path = self._buddy()
        try:
            b.tool_runner = Mock()
            b.tool_runner.run.return_value = ToolRunResult(
                ok=True, text="It is sunny.", used_tools=True,
                tool_names=["web_search"],
            )

            assert b._process_text(
                "what is the weather in London?") == "It is sunny."
            assert b.tool_runner.run.called
        finally:
            os.unlink(path)

    def test_web_search_with_photo_words_is_not_a_gallery_request(self):
        from desk_buddy.tools.runner import ToolRunResult

        b, path = self._buddy()
        try:
            b.tool_runner = Mock()
            b.tool_runner.run.return_value = ToolRunResult(
                ok=True, text="Here are cats.", used_tools=True,
                tool_names=["web_search"],
            )

            assert b._process_text(
                "search the web for pictures of cats") == "Here are cats."

            _, kwargs = b.tool_runner.run.call_args
            assert kwargs["include_photos"] is False
            assert kwargs["include_web"] is True
        finally:
            os.unlink(path)

    def test_web_tool_declining_falls_back_to_searxng(self):
        from desk_buddy.tools.runner import ToolRunResult

        b, path = self._buddy()
        try:
            b.tool_runner = Mock()
            b.tool_runner.run.return_value = ToolRunResult(
                ok=True, text="Unverified guess.", used_tools=False,
            )
            b.search.search = Mock(return_value=[
                {"title": "T", "snippet": "S", "url": "http://x"}])
            b.llm.generate = Mock(return_value="Answer from real results.")

            assert b._process_text("search the web for cats") == \
                "Answer from real results."
        finally:
            os.unlink(path)

    def test_plain_conversation_does_not_use_web(self):
        b, path = self._buddy()
        try:
            b.tool_runner = Mock()
            assert b._handle_web_request(
                "tell me a joke", "conversation") is None
            assert not b.tool_runner.run.called
        finally:
            os.unlink(path)
