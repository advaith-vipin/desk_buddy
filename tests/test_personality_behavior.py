"""Tests for the lightweight companion behavior layer."""

from datetime import datetime, timedelta
from types import SimpleNamespace

from desk_buddy.companion.behavior import CompanionBehavior
from desk_buddy.companion.memory import MemoryCategory, MemoryImportance


class MemoryStub:
    def __init__(self, memories=None):
        self.items = list(memories or [])

    def add(self, **kwargs):
        item = SimpleNamespace(
            id=str(len(self.items)), content=kwargs["content"],
            category=kwargs["category"].value, importance=kwargs["importance"].value,
            tags=kwargs.get("tags", []),
        )
        self.items.append(item)
        return item

    def search(self, query="", category=None, min_importance=None, limit=20, **_kwargs):
        items = list(self.items)
        if category is not None:
            items = [item for item in items if item.category == category.value]
        if query:
            items = [
                item for item in items
                if query.lower() in item.content.lower()
                or any(query.lower() in tag.lower() for tag in item.tags)
            ]
        if min_importance is not None:
            items = [item for item in items if item.importance >= min_importance.value]
        return items[:limit]


class PersonalityStub:
    def __init__(self):
        self.interactions = []

    def record_interaction(self, topics=None):
        self.interactions.append(topics)


def _behavior(monkeypatch, settings, clock, memories=None):
    from desk_buddy.companion import behavior as behavior_module

    monkeypatch.setattr(
        behavior_module.config,
        "get",
        lambda section, key, default=None: settings.get(key, default),
    )
    return CompanionBehavior(
        memory=MemoryStub(memories), personality=PersonalityStub(), clock=clock
    )


def test_personality_settings_shape_prompt_and_respect_low_humor(monkeypatch):
    behavior = _behavior(
        monkeypatch,
        {"intensity": 0.2, "humor": 0.0},
        clock=lambda: 100.0,
    )

    prompt = behavior.style_instructions("How does this work?")

    assert "friendly, curious robot companion" in prompt
    assert "personality subtle" in prompt
    assert "little or no humor" in prompt


def test_relevant_preferences_are_reused_in_prompt_memory(monkeypatch):
    memory = MemoryStub()
    from desk_buddy.companion import behavior as behavior_module
    monkeypatch.setattr(
        behavior_module.config, "get",
        lambda section, key, default=None: default,
    )
    behavior = CompanionBehavior(
        memory=memory, personality=PersonalityStub(), clock=lambda: 100.0
    )
    behavior.remember_turn(
        "I prefer short spoken answers",
        "Got it, I'll keep replies brief.",
    )

    context = behavior.memory_context("How should you answer me?")

    assert "User preference" in context
    assert "short spoken answers" in context
    assert memory.items[0].category == MemoryCategory.PREFERENCE.value
    assert memory.items[0].importance == MemoryImportance.MEDIUM.value


def test_reminder_announcements_match_reminder_type_and_keep_meaning(monkeypatch):
    behavior = _behavior(monkeypatch, {"humor": 0.9}, clock=lambda: 100.0)
    due = (datetime.now() + timedelta(minutes=5)).replace(second=0, microsecond=0)
    chore = SimpleNamespace(
        title="Take out the trash", description="put bins outside before collection",
        due_at=due.isoformat(),
    )
    medicine = SimpleNamespace(
        title="Take medicine", description="take the evening dose",
        due_at=due.isoformat(),
    )

    chore_text = behavior.reminder_announcement(chore).lower()
    medicine_text = behavior.reminder_announcement(medicine).lower()

    assert "take out the trash" in chore_text
    assert "bins outside before collection" in chore_text
    # Chore comments for high humor: laundry, future self, or robotics reference
    assert (
        "laundry" in chore_text
        or "future self" in chore_text
        or "robotics" in chore_text
        or "chores aren't going to do themselves" in chore_text
    )
    assert "evening dose" in medicine_text
    assert "get ready" in medicine_text
    assert "calendar invites" not in medicine_text


def test_idle_comments_wait_for_cooldown_and_never_need_an_llm(monkeypatch):
    now = [1000.0]
    behavior = _behavior(
        monkeypatch,
        {"independent_comments": True, "comment_frequency_min": 15},
        clock=lambda: now[0],
    )

    assert behavior.idle_comment() is None
    now[0] += 15 * 60
    comment = behavior.idle_comment()
    assert comment
    assert isinstance(comment, str)
    assert behavior.idle_comment() is None


def test_interaction_resets_idle_cooldown_and_independent_comments_can_be_disabled(monkeypatch):
    now = [1000.0]
    settings = {"independent_comments": True, "comment_frequency_min": 15}
    behavior = _behavior(monkeypatch, settings, clock=lambda: now[0])
    now[0] += 14 * 60
    behavior.note_interaction()
    now[0] += 2 * 60
    assert behavior.idle_comment() is None

    settings["independent_comments"] = False
    now[0] += 30 * 60
    assert behavior.idle_comment() is None


def test_personality_settings_persist_across_gui_restart(monkeypatch, tmp_path):
    import desk_buddy_gui

    settings_path = tmp_path / "gui_settings.json"
    monkeypatch.setattr(desk_buddy_gui, "SETTINGS_PATH", settings_path)
    gui = desk_buddy_gui.DeskBuddyGUI.__new__(desk_buddy_gui.DeskBuddyGUI)
    gui.settings = {
        "personality": {
            "intensity": 0.4,
            "comment_frequency_min": 120,
            "humor": 0.7,
            "independent_comments": False,
            "reminder_announcements": True,
            "notification_sounds": False,
        }
    }

    assert gui._save_settings()
    loaded = desk_buddy_gui.load_gui_settings()

    assert loaded["personality"] == gui.settings["personality"]
