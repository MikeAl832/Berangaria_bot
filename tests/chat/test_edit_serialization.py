import asyncio
import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from berangaria import app
from berangaria.chat import handlers
from berangaria.core import state


@pytest.fixture(autouse=True)
def _allow_test_group(monkeypatch):
    monkeypatch.setattr(handlers, "ALLOWED_GROUPS", [-100])


def make_update(
    *,
    text: str | None = "новый текст",
    caption: str | None = None,
    message_id: int = 10,
    is_bot: bool = False,
):
    return SimpleNamespace(edited_message=SimpleNamespace(
        chat=SimpleNamespace(id=-100, type="supergroup"),
        from_user=SimpleNamespace(id=42, is_bot=is_bot),
        message_id=message_id,
        text=text,
        caption=caption,
    ))


@pytest.mark.parametrize("freeze", [True, False])
def test_history_edit_waits_for_turn_and_rechecks_sent_flag(monkeypatch, freeze):
    key = state.get_history_key(-100, False, 42)
    row = {
        "role": "user",
        "content": "[User: Миша] [Message: старый текст]",
        "mid": 10,
        "provider_sent": False,
        "telegram_messages": [{"mid": 10, "text": "старый текст"}],
    }
    handlers.histories[key] = [row]
    save = Mock(return_value=True)
    update_source = Mock()
    monkeypatch.setattr(handlers, "save_history", save)
    monkeypatch.setattr(state, "update_memory_source_text", update_source)
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    async def run():
        lock = state.get_turn_lock(key)
        await lock.acquire()
        snapshot = copy.deepcopy(row)
        task = asyncio.create_task(handlers.handle_edited_message(make_update(), context))
        try:
            await asyncio.sleep(0)
            assert not task.done()
            assert row == snapshot
            save.assert_not_called()
            row["provider_sent"] = freeze
        finally:
            lock.release()
            await asyncio.wait_for(task, timeout=1)

    asyncio.run(run())
    if freeze:
        assert row["telegram_messages"][0]["text"] == "старый текст"
        save.assert_not_called()
        update_source.assert_not_called()
    else:
        assert row["telegram_messages"][0]["text"] == "новый текст"
        save.assert_called_once_with(key)
        update_source.assert_called_once_with(
            scope=key, message_id=10, text="новый текст"
        )


def test_buffer_edit_does_not_wait_for_active_turn(monkeypatch):
    key = state.get_history_key(-100, False, 42)
    message = {"message_id": 10, "text": "старый", "telegram_text": "старый"}
    handlers.message_buffer["-100_42"] = {"messages": [message]}
    update_source = Mock()
    monkeypatch.setattr(state, "update_memory_source_text", update_source)
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    async def run():
        async with state.get_turn_lock(key):
            await asyncio.wait_for(
                handlers.handle_edited_message(make_update(), context), timeout=1
            )

    asyncio.run(run())
    assert message["text"] == "новый текст"
    assert message["telegram_text"] == "новый текст"
    update_source.assert_called_once_with(
        scope=key, message_id=10, text="новый текст"
    )


def test_edit_handler_does_not_block_update_processor():
    application = Mock()
    app.register_handlers(application)
    registered = [call.args[0] for call in application.add_handler.call_args_list]
    edit_handlers = [
        handler for handler in registered
        if handler.callback is handlers.handle_edited_message
    ]
    assert len(edit_handlers) == 1
    assert edit_handlers[0].block is False


@pytest.mark.parametrize(
    ("text", "caption"),
    [
        (None, ""),
        ("https://vm.tiktok.com/ZM12345/", None),
    ],
)
def test_empty_edit_in_buffer_abandons_memory_source(isolated_db, text, caption):
    key = state.get_history_key(-100, False, 42)
    source_id = state.insert_memory_source(
        scope=key,
        author_id="42",
        author_name="Миша",
        message_id=10,
        created_at=1000.0,
        text="я переехал в Казань",
        status="waiting",
    )
    message = {
        "message_id": 10,
        "text": "я переехал в Казань",
        "telegram_text": "я переехал в Казань",
        "memory_source_id": source_id,
    }
    handlers.message_buffer["-100_42"] = {"messages": [message]}
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    asyncio.run(
        handlers.handle_edited_message(
            make_update(text=text, caption=caption, message_id=10),
            context,
        )
    )

    assert message["text"] == ""
    assert message["telegram_text"] == ""
    sources = state.list_memory_sources()
    assert len(sources) == 1
    assert sources[0].id == source_id
    assert sources[0].status == "abandoned"
    assert sources[0].text == ""
    assert state.release_memory_sources([source_id]) == 0


@pytest.mark.parametrize("freeze", [False, True])
def test_empty_edit_in_history_abandons_unsent_source_only(isolated_db, freeze):
    key = state.get_history_key(-100, False, 42)
    source_id = state.insert_memory_source(
        scope=key,
        author_id="42",
        author_name="Миша",
        message_id=11,
        created_at=1000.0,
        text="работаю в банке",
        status="pending",
    )
    row = {
        "role": "user",
        "content": "[User: Миша] [Message: работаю в банке]",
        "mid": 11,
        "provider_sent": freeze,
        "telegram_messages": [{"mid": 11, "text": "работаю в банке"}],
    }
    handlers.histories[key] = [row]
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    asyncio.run(
        handlers.handle_edited_message(
            make_update(text="https://www.tiktok.com/@user/video/123", message_id=11),
            context,
        )
    )

    sources = state.list_memory_sources()
    assert len(sources) == 1
    assert sources[0].id == source_id
    if freeze:
        assert sources[0].status == "pending"
        assert sources[0].text == "работаю в банке"
    else:
        assert sources[0].status == "abandoned"
        assert sources[0].text == ""
        assert row["telegram_messages"][0]["text"] == ""
        assert "[Message: (сообщение без текста)]" in row["content"]


def test_bot_empty_edit_does_not_touch_memory_sources(monkeypatch):
    key = state.get_history_key(-100, False, 42)
    row = {
        "role": "user",
        "content": "[Bot: Helper] [Message: старое]",
        "mid": 12,
        "provider_sent": False,
        "telegram_messages": [{"mid": 12, "text": "старое"}],
    }
    handlers.histories[key] = [row]
    save = Mock(return_value=True)
    update_source = Mock()
    abandon_source = Mock()
    monkeypatch.setattr(handlers, "save_history", save)
    monkeypatch.setattr(state, "update_memory_source_text", update_source)
    monkeypatch.setattr(state, "abandon_memory_source_by_message", abandon_source)
    context = SimpleNamespace(bot=SimpleNamespace(id=999))

    asyncio.run(
        handlers.handle_edited_message(
            make_update(text="", message_id=12, is_bot=True),
            context,
        )
    )

    save.assert_called_once_with(key)
    update_source.assert_not_called()
    abandon_source.assert_not_called()
