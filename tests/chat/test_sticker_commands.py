import asyncio
from types import SimpleNamespace

import pytest
from telegram import InlineKeyboardMarkup, LinkPreviewOptions
from telegram.constants import KeyboardButtonStyle, ParseMode
from telegram.error import BadRequest

from berangaria.chat import sticker_commands
from berangaria.core import state


class _StatusMessage:
    def __init__(self, text: str, *, edit_side_effects=None):
        self.text = text
        self.edits: list[str] = []
        self.edit_calls: list[tuple[str, dict]] = []
        self._edit_side_effects = list(edit_side_effects or [])

    async def edit_text(self, text: str, **kwargs):
        if self._edit_side_effects:
            effect = self._edit_side_effects.pop(0)
            if isinstance(effect, Exception):
                raise effect
        self.text = text
        self.edits.append(text)
        self.edit_calls.append((text, kwargs))
        return self


class _Message:
    def __init__(self, *, reply_to_message=None, on_reply=None, edit_side_effects=None):
        self.reply_to_message = reply_to_message
        self.replies: list[tuple[str, dict]] = []
        self.sent_messages: list[_StatusMessage] = []
        self._on_reply = on_reply
        self._edit_side_effects = edit_side_effects

    async def reply_text(self, text: str, **kwargs):
        if self._on_reply is not None:
            self._on_reply(text, kwargs)
        self.replies.append((text, kwargs))
        msg = _StatusMessage(text, edit_side_effects=self._edit_side_effects)
        self.sent_messages.append(msg)
        return msg


class _CallbackQuery:
    def __init__(
        self,
        *,
        user_id: int | None,
        data: str,
        is_bot: bool = False,
        message=None,
    ):
        self.from_user = (
            SimpleNamespace(id=user_id, first_name="Tester", is_bot=is_bot)
            if user_id is not None
            else None
        )
        self.data = data
        self.message = message
        self.answers: list[tuple[str, dict]] = []

    async def answer(self, text: str = "", **kwargs):
        self.answers.append((text, kwargs))


def _make_sticker(
    *,
    file_id: str = "st_file_1",
    file_unique_id: str = "st_uniq_1",
    emoji: str = "😂",
    set_name: str = "TestPack",
    is_animated: bool = False,
    is_video: bool = False,
    thumbnail=None,
    file_size: int = 1234,
):
    return SimpleNamespace(
        file_id=file_id,
        file_unique_id=file_unique_id,
        emoji=emoji,
        set_name=set_name,
        is_animated=is_animated,
        is_video=is_video,
        thumbnail=thumbnail,
        file_size=file_size,
    )


def _make_update(
    *,
    user_id: int,
    chat_id: int = 100,
    chat_type: str = "private",
    is_bot: bool = False,
    reply_sticker=None,
    on_reply=None,
    edit_side_effects=None,
):
    reply_msg = (
        SimpleNamespace(sticker=reply_sticker)
        if reply_sticker is not None
        else None
    )
    return SimpleNamespace(
        message=_Message(
            reply_to_message=reply_msg,
            on_reply=on_reply,
            edit_side_effects=edit_side_effects,
        ),
        effective_user=SimpleNamespace(id=user_id, first_name="Tester", is_bot=is_bot),
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
    )


def _sample_caption(
    *,
    emotion: str = "смех",
    text_on_sticker: str = "ОРУ",
    description: str = "Кот громко смеётся.",
):
    return {
        "emotion": emotion,
        "secondary_emotions": ["восторг"],
        "action": "смеётся до слёз",
        "use_cases": ["когда смешно"],
        "situation": "Уместно в ответ на удачную шутку.",
        "keywords": ["смех", "лол"],
        "character": "",
        "franchise": "",
        "text_on_sticker": text_on_sticker,
        "description": description,
    }


def _extract_single_button(markup):
    assert isinstance(markup, InlineKeyboardMarkup)
    assert len(markup.inline_keyboard) == 1
    assert len(markup.inline_keyboard[0]) == 1
    return markup.inline_keyboard[0][0]


@pytest.fixture(autouse=True)
def _clean_sticker_command_globals():
    sticker_commands._ACTIVE_PACK_IMPORTS.clear()
    sticker_commands._ACTIVE_PACK_TASKS.clear()
    sticker_commands._CANCEL_TOKENS.clear()
    sticker_commands._STARTED_PACK_IMPORTS.clear()
    sticker_commands._BACKGROUND_TASKS.clear()
    yield
    for task in list(sticker_commands._BACKGROUND_TASKS):
        if not task.done():
            task.cancel()
    sticker_commands._ACTIVE_PACK_IMPORTS.clear()
    sticker_commands._ACTIVE_PACK_TASKS.clear()
    sticker_commands._CANCEL_TOKENS.clear()
    sticker_commands._STARTED_PACK_IMPORTS.clear()
    sticker_commands._BACKGROUND_TASKS.clear()


# ============================ ACCESS CONTROL ============================


def test_steal_and_addpack_access_control(monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    called = []

    async def fail_download(*args, **kwargs):
        called.append("download")
        return b"bytes", "image/webp"

    async def fail_get_set(name):
        called.append(f"get_set:{name}")
        return SimpleNamespace(stickers=[])

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fail_download)
    ctx = SimpleNamespace(args=["MyPack"], bot=SimpleNamespace(get_sticker_set=fail_get_set))

    # Non-owner human in DM gets explicit refusal.
    dm_stranger = _make_update(user_id=7, chat_id=7, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(dm_stranger, ctx))
    assert dm_stranger.message.replies == [("⛔ Команда доступна только владельцу.", {})]

    dm_stranger_pack = _make_update(user_id=7, chat_id=7, chat_type="private")
    asyncio.run(sticker_commands.addpack_command(dm_stranger_pack, ctx))
    assert dm_stranger_pack.message.replies == [("⛔ Команда доступна только владельцу.", {})]

    # Non-owner human in group is silently ignored.
    grp_stranger = _make_update(user_id=7, chat_id=-100, chat_type="supergroup", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(grp_stranger, ctx))
    assert grp_stranger.message.replies == []

    grp_stranger_pack = _make_update(user_id=7, chat_id=-100, chat_type="supergroup")
    asyncio.run(sticker_commands.addpack_command(grp_stranger_pack, ctx))
    assert grp_stranger_pack.message.replies == []

    # Stranger bots are ALWAYS silently ignored (both DM and group).
    dm_bot = _make_update(user_id=8, chat_id=8, chat_type="private", is_bot=True, reply_sticker=_make_sticker())
    grp_bot = _make_update(user_id=8, chat_id=-100, chat_type="supergroup", is_bot=True)
    asyncio.run(sticker_commands.steal_command(dm_bot, ctx))
    asyncio.run(sticker_commands.addpack_command(dm_bot, ctx))
    asyncio.run(sticker_commands.steal_command(grp_bot, ctx))
    asyncio.run(sticker_commands.addpack_command(grp_bot, ctx))
    assert dm_bot.message.replies == []
    assert grp_bot.message.replies == []
    assert called == []


# ============================ /steal ============================


def test_steal_without_replied_sticker_shows_usage(monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    update = _make_update(user_id=42, chat_id=-100, chat_type="supergroup", reply_sticker=None)

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    assert len(update.message.replies) == 1
    assert "Ответь этой командой на стикер" in update.message.replies[0][0]


def test_steal_static_sticker_status_to_card_edit_flow(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    timeline: list[str] = []
    downloaded = []
    captioned = []
    upserted = []

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        timeline.append("download")
        downloaded.append((file_id, return_bytes, file_size))
        return b"RIFF\x00\x00\x00\x00WEBP", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        timeline.append("caption")
        captioned.append((image_bytes, mime_type, emoji, set_name))
        return _sample_caption(
            emotion="восторг",
            text_on_sticker="КЛАСС",
            description="Огненный кот в восторге.",
        )

    def fake_upsert(records):
        timeline.append("upsert")
        upserted.append(records)
        return len(records)

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", fake_upsert)

    sticker = _make_sticker(
        file_id="static_fid_1",
        file_unique_id="static_uid_1",
        emoji="🔥",
        set_name="FirePack",
        file_size=4321,
    )
    update = _make_update(
        user_id=42,
        chat_id=-100555,
        chat_type="supergroup",
        reply_sticker=sticker,
        on_reply=lambda text, _kwargs: timeline.append(f"reply:{text}"),
    )

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    # Transient HTML status sent BEFORE download/caption/upsert.
    assert timeline == [
        "reply:⏳ <b>Разбираю стикер...</b>",
        "download",
        "caption",
        "upsert",
    ]
    assert downloaded == [("static_fid_1", True, 4321)]
    assert captioned == [(b"RIFF\x00\x00\x00\x00WEBP", "image/webp", "🔥", "FirePack")]
    assert len(upserted) == 1
    assert len(upserted[0]) == 1
    assert upserted[0][0]["file_id"] == "static_fid_1"
    assert upserted[0][0]["file_unique_id"] == "static_uid_1"
    assert state.count_learned_stickers() == 1
    learned = state.list_learned_stickers()
    assert learned[0]["file_id"] == "static_fid_1"
    assert learned[0]["text_on_sticker"] == "КЛАСС"

    # Exactly one reply was sent, then edited into the final HTML card.
    assert len(update.message.replies) == 1
    initial_text, initial_kwargs = update.message.replies[0]
    assert initial_text == "⏳ <b>Разбираю стикер...</b>"
    assert initial_kwargs["parse_mode"] == ParseMode.HTML
    assert initial_kwargs["link_preview_options"] == LinkPreviewOptions(is_disabled=True)

    status_msg = update.message.sent_messages[0]
    assert len(status_msg.edit_calls) == 1
    card_text, card_kwargs = status_msg.edit_calls[0]
    assert card_kwargs["parse_mode"] == ParseMode.HTML
    assert card_kwargs["link_preview_options"] == LinkPreviewOptions(is_disabled=True)
    assert card_text.startswith("✅ <b>Стикер добавлен в базу</b>")
    assert "<blockquote>" in card_text and "</blockquote>" in card_text
    assert "🔥" in card_text
    assert "восторг" in card_text
    assert "КЛАСС" in card_text
    assert "Огненный кот в восторге." in card_text
    assert "<code>FirePack</code>" in card_text
    assert "Всего добавлено: 1" in card_text


def test_steal_escapes_untrusted_html_in_all_fields(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        return b"webp", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(
            emotion='<b>злость</b> & "крик"',
            text_on_sticker="<script>alert('xss')</script>",
            description='Кот < смотрит & "думает" >',
        )

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(
        sticker_commands.stickers_store,
        "upsert_stickers",
        lambda recs: len(recs),
    )

    sticker = _make_sticker(
        file_id="xss_fid",
        file_unique_id="xss_uid",
        emoji='<img src="x">&',
        set_name='Pack<"1">&\'2\'',
    )
    update = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=sticker)

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    card_text = update.message.sent_messages[0].edits[-1]
    assert "<script>" not in card_text
    assert "<img" not in card_text
    assert '<b>злость</b>' not in card_text
    assert "&lt;img src=&quot;x&quot;&gt;&amp;" in card_text
    assert "&lt;b&gt;злость&lt;/b&gt; &amp; &quot;крик&quot;" in card_text
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in card_text
    assert "Кот &lt; смотрит &amp; &quot;думает&quot; &gt;" in card_text
    assert "<code>Pack&lt;&quot;1&quot;&gt;&amp;&#x27;2&#x27;</code>" in card_text


@pytest.mark.parametrize(
    ("is_animated", "is_video"),
    [(True, False), (False, True)],
)
def test_steal_animated_and_video_stickers_use_thumbnail_preview(
    isolated_db, monkeypatch, is_animated, is_video
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    downloaded_ids = []
    upserted = []

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        downloaded_ids.append(file_id)
        return b"\xff\xd8\xff\xe0", "image/jpeg"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(emotion="удивление", text_on_sticker="")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(
        sticker_commands.stickers_store,
        "upsert_stickers",
        lambda recs: upserted.extend(recs) or len(recs),
    )

    thumb = SimpleNamespace(file_id="thumb_fid_99", file_size=900)
    sticker = _make_sticker(
        file_id="sendable_anim_fid",
        file_unique_id="anim_uid_99",
        set_name="",
        is_animated=is_animated,
        is_video=is_video,
        thumbnail=thumb,
    )
    update = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=sticker)

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    # Downloaded thumbnail, but persisted/indexed the sendable sticker.file_id.
    assert downloaded_ids == ["thumb_fid_99"]
    assert upserted[0]["file_id"] == "sendable_anim_fid"
    assert state.list_learned_stickers()[0]["file_id"] == "sendable_anim_fid"
    card_text = update.message.sent_messages[0].edits[-1]
    assert "удивление" in card_text
    assert "Текст:" not in card_text
    assert "Пак:" not in card_text


def test_steal_animated_without_thumbnail_explains_unavailable(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    sticker = _make_sticker(is_animated=True, thumbnail=None)
    update = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=sticker)

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    assert "превью" in update.message.replies[0][0].lower()
    assert state.count_learned_stickers() == 0


def test_steal_handles_download_gemini_and_qdrant_errors_via_status_edit(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)

    # 1) Download fails -> edits transient status message in place.
    async def download_boom(*args, **kwargs):
        raise RuntimeError("telegram timeout")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", download_boom)
    upd0 = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(upd0, SimpleNamespace()))
    assert len(upd0.message.replies) == 1
    assert "Не удалось скачать стикер" in upd0.message.sent_messages[0].edits[-1]
    assert state.count_learned_stickers() == 0

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        return b"webp-bytes", "image/webp"

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)

    # 2) Gemini returns None -> no DB write, status message edited with error.
    async def gemini_none(*args, **kwargs):
        return None

    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", gemini_none)
    upd1 = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(upd1, SimpleNamespace()))
    assert len(upd1.message.replies) == 1
    assert "Gemini" in upd1.message.sent_messages[0].edits[-1]
    assert state.count_learned_stickers() == 0

    # 3) Gemini succeeds, Qdrant fails -> saved in SQLite, status message edited with warning card.
    async def gemini_ok(*args, **kwargs):
        return _sample_caption(emotion="грусть", text_on_sticker="")

    def qdrant_boom(records):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", gemini_ok)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", qdrant_boom)
    upd2 = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(upd2, SimpleNamespace()))

    assert state.count_learned_stickers() == 1
    assert len(upd2.message.replies) == 1
    card_text = upd2.message.sent_messages[0].edits[-1]
    assert "Qdrant" in card_text
    assert "грусть" in card_text
    assert "Всего добавлено: 1" in card_text


# ============================ /addpack ============================


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("my_pack_123", "my_pack_123"),
        ("https://t.me/addstickers/MyPack", "MyPack"),
        ("http://t.me/addstickers/MyPack/", "MyPack"),
        ("t.me/addstickers/Cats_2026", "Cats_2026"),
        ("https://telegram.me/addstickers/DogsPack?ref=1", "DogsPack"),
        ("telegram.dog/addstickers/FoxPack", "FoxPack"),
        ("", None),
        ("   ", None),
        ("bad pack", None),
        ("../escape", None),
        ("pack!@#", None),
        ("https://evil.com/addstickers/MyPack", None),
        ("https://t.me/MyPack", None),
        ("https://t.me/addstickers/MyPack/extra", None),
        ("https://user:pass@t.me/addstickers/MyPack", None),
        ("a" * 65, None),
    ],
)
def test_parse_pack_name(raw, expected):
    assert sticker_commands._parse_pack_name(raw) == expected


def test_addpack_missing_or_invalid_arg_shows_usage(monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    upd_missing = _make_update(user_id=42, chat_id=42, chat_type="private")
    asyncio.run(sticker_commands.addpack_command(upd_missing, SimpleNamespace(args=[])))
    assert "/addpack" in upd_missing.message.replies[0][0]
    assert not sticker_commands._BACKGROUND_TASKS

    upd_invalid = _make_update(user_id=42, chat_id=42, chat_type="private")
    asyncio.run(
        sticker_commands.addpack_command(
            upd_invalid,
            SimpleNamespace(args=["https://evil.com/addstickers/hack"]),
        )
    )
    assert "/addpack" in upd_invalid.message.replies[0][0]
    assert not sticker_commands._BACKGROUND_TASKS


def test_addpack_runs_in_background_blocks_duplicates_and_skips_existing(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)

    # Pre-seed one learned sticker so incremental re-run skips it.
    existing_rec = sticker_commands.stickers_store.build_learned_sticker_record(
        file_id="old_fid",
        file_unique_id="uid_existing",
        set_name="CoolPack",
        emoji="🙂",
        caption_data=_sample_caption(emotion="спокойствие", text_on_sticker=""),
    )
    assert state.upsert_learned_sticker(existing_rec, added_by=42)

    gate = asyncio.Event()
    downloaded_ids: list[str] = []
    upserted_batches: list[list[dict]] = []

    pack_stickers = [
        _make_sticker(file_id="old_fid_new", file_unique_id="uid_existing", set_name="CoolPack"),
        _make_sticker(file_id="static_fid_2", file_unique_id="uid_new_static", set_name="CoolPack"),
        _make_sticker(
            file_id="anim_fid_3",
            file_unique_id="uid_new_anim",
            set_name="CoolPack",
            is_animated=True,
            thumbnail=SimpleNamespace(file_id="thumb_fid_3", file_size=500),
        ),
        _make_sticker(
            file_id="vid_no_thumb",
            file_unique_id="uid_no_thumb",
            set_name="CoolPack",
            is_video=True,
            thumbnail=None,
        ),
        _make_sticker(file_id="fail_gemini_fid", file_unique_id="uid_gemini_fail", set_name="CoolPack"),
    ]

    async def fake_get_sticker_set(name: str):
        assert name == "CoolPack"
        await gate.wait()
        return SimpleNamespace(stickers=pack_stickers)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        downloaded_ids.append(file_id)
        return f"img:{file_id}".encode(), "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        if image_bytes == b"img:fail_gemini_fid":
            return None
        return _sample_caption(emotion="радость", text_on_sticker="")

    def fake_upsert(records):
        upserted_batches.append(list(records))
        return len(records)

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", fake_upsert)

    async def scenario():
        ctx1 = SimpleNamespace(
            args=["https://t.me/addstickers/CoolPack"],
            bot=SimpleNamespace(get_sticker_set=fake_get_sticker_set),
        )
        upd1 = _make_update(user_id=42, chat_id=42, chat_type="private")
        await sticker_commands.addpack_command(upd1, ctx1)

        # Returned promptly with HTML card + red Danger cancel button while worker waits.
        initial_text, initial_kwargs = upd1.message.replies[0]
        assert initial_text == (
            "📦 <b>Импорт стикерпака</b> <code>CoolPack</code>\n"
            "<blockquote>Подключаюсь к Telegram...</blockquote>"
        )
        assert initial_kwargs["parse_mode"] == ParseMode.HTML
        assert initial_kwargs["link_preview_options"] == LinkPreviewOptions(is_disabled=True)
        cancel_btn = _extract_single_button(initial_kwargs["reply_markup"])
        assert cancel_btn.text == "⏹ Отменить"
        assert cancel_btn.callback_data == "addpack:cancel:CoolPack"
        assert cancel_btn.style == KeyboardButtonStyle.DANGER
        assert len(cancel_btn.callback_data.encode("utf-8")) <= 64

        assert len(sticker_commands._BACKGROUND_TASKS) == 1
        assert "coolpack" in sticker_commands._ACTIVE_PACK_IMPORTS
        assert "coolpack" in sticker_commands._ACTIVE_PACK_TASKS

        # Concurrent duplicate import (different casing + raw name) is rejected.
        ctx2 = SimpleNamespace(
            args=["coolpack"],
            bot=SimpleNamespace(get_sticker_set=fake_get_sticker_set),
        )
        upd2 = _make_update(user_id=42, chat_id=42, chat_type="private")
        await sticker_commands.addpack_command(upd2, ctx2)
        assert "уже загружается" in upd2.message.replies[0][0]
        assert len(sticker_commands._BACKGROUND_TASKS) == 1

        # Let background worker finish.
        gate.set()
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))
        return upd1

    upd1 = asyncio.run(scenario())

    # Background bookkeeping cleaned up cleanly.
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
    assert not sticker_commands._ACTIVE_PACK_TASKS
    assert not sticker_commands._CANCEL_TOKENS
    assert not sticker_commands._BACKGROUND_TASKS

    # Skipped existing sticker wasn't downloaded; animated used thumbnail.
    assert downloaded_ids == ["static_fid_2", "thumb_fid_3", "fail_gemini_fid"]

    # Batch Qdrant upsert called once with the 2 newly learned stickers.
    assert len(upserted_batches) == 1
    assert [rec["file_id"] for rec in upserted_batches[0]] == [
        "static_fid_2",
        "anim_fid_3",
    ]
    assert state.count_learned_stickers() == 3

    final_text, final_kwargs = upd1.message.sent_messages[0].edit_calls[-1]
    assert final_kwargs["parse_mode"] == ParseMode.HTML
    assert final_kwargs["reply_markup"] is None
    assert "<code>CoolPack</code>" in final_text
    assert "Добавлено: <b>2</b>" in final_text
    assert "Пропущено: <b>1</b>" in final_text
    assert "Ошибок: <b>2</b>" in final_text
    assert "Всего выученных стикеров: <b>3</b>" in final_text


def test_addpack_progress_bar_edits_and_transient_edit_resilience(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)
    monkeypatch.setattr(sticker_commands, "_PROGRESS_EDIT_EVERY_STICKERS", 4)
    monkeypatch.setattr(sticker_commands, "_PROGRESS_EDIT_INTERVAL_SECONDS", 2.0)

    # Pre-seed 1 existing sticker so progress bar counts added, skipped, and failed.
    existing_rec = sticker_commands.stickers_store.build_learned_sticker_record(
        file_id="seed_fid",
        file_unique_id="u_0",
        set_name="ProgressPack",
        emoji="🙂",
        caption_data=_sample_caption(emotion="спокойствие", text_on_sticker=""),
    )
    assert state.upsert_learned_sticker(existing_rec, added_by=42)

    # Fake monotonic clock: first 4 stickers finish within 1.0s (throttled),
    # sticker #5 crosses 2.0s -> progress edit #1 (fails with "Message is not modified"),
    # sticker #9 crosses another 2.0s -> progress edit #2 succeeds with progress bar!
    clock = {"now": 100.0}
    monkeypatch.setattr(sticker_commands.time, "monotonic", lambda: clock["now"])

    stickers = [
        _make_sticker(file_id=f"f_{i}", file_unique_id=f"u_{i}", set_name="ProgressPack")
        for i in range(10)
    ]
    # Make u_2 fail captioning so failed counter is non-zero.
    call_idx = {"n": 0}

    async def fake_get_set(name: str):
        return SimpleNamespace(stickers=stickers)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        call_idx["n"] += 1
        # Advance clock slowly at first, then cross 2.0s at sticker #5 and again at #9.
        if file_id == "f_4":
            clock["now"] = 102.5
        elif file_id == "f_8":
            clock["now"] = 105.0
        return f"img:{file_id}".encode(), "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        if image_bytes == b"img:f_2":
            return None
        return _sample_caption(emotion="мем", text_on_sticker="")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(
        sticker_commands.stickers_store,
        "upsert_stickers",
        lambda recs: len(recs),
    )

    async def scenario():
        # First progress edit raises BadRequest("Message is not modified") -> ignored safely.
        upd = _make_update(
            user_id=42,
            chat_id=42,
            chat_type="private",
            edit_side_effects=[BadRequest("Message is not modified")],
        )
        ctx = SimpleNamespace(
            args=["ProgressPack"],
            bot=SimpleNamespace(get_sticker_set=fake_get_set),
        )
        await sticker_commands.addpack_command(upd, ctx)
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))
        return upd

    upd = asyncio.run(scenario())

    edit_calls = upd.message.sent_messages[0].edit_calls
    # Edit 1 (at 5/10) hit BadRequest("Message is not modified"); Edit 2 (at 9/10) succeeded;
    # Edit 3 is the final summary card.
    assert len(edit_calls) == 2

    progress_text, progress_kwargs = edit_calls[0]
    assert "<code>[▰▰▰▰▰▰▰▰▰▱] 9/10</code> · ✅ 7 · ⏭ 1 · ❌ 1" in progress_text
    assert progress_kwargs["parse_mode"] == ParseMode.HTML
    progress_btn = _extract_single_button(progress_kwargs["reply_markup"])
    assert progress_btn.text == "⏹ Отменить"
    assert progress_btn.style == KeyboardButtonStyle.DANGER

    final_text, final_kwargs = edit_calls[1]
    assert final_kwargs["reply_markup"] is None
    assert "<code>[▰▰▰▰▰▰▰▰▰▰] 10/10</code>" in final_text
    assert "Добавлено: <b>8</b>" in final_text
    assert "Пропущено: <b>1</b>" in final_text
    assert "Ошибок: <b>1</b>" in final_text


def test_addpack_long_pack_name_uses_token_under_64_bytes_and_cancels(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)

    long_pack_name = "VeryLongTelegramStickerPackName_" + "A" * 32
    assert len(long_pack_name) == 64
    assert len(f"addpack:cancel:{long_pack_name}".encode()) > 64

    started = asyncio.Event()
    gate = asyncio.Event()

    async def slow_get_set(name: str):
        assert name == long_pack_name
        started.set()
        await gate.wait()
        return SimpleNamespace(stickers=[])

    async def scenario():
        upd = _make_update(user_id=42, chat_id=42, chat_type="private")
        ctx = SimpleNamespace(
            args=[long_pack_name],
            bot=SimpleNamespace(get_sticker_set=slow_get_set),
        )
        await sticker_commands.addpack_command(upd, ctx)
        await started.wait()

        initial_kwargs = upd.message.replies[0][1]
        cancel_btn = _extract_single_button(initial_kwargs["reply_markup"])
        assert cancel_btn.style == KeyboardButtonStyle.DANGER
        assert cancel_btn.callback_data.startswith("addpack:cancel:")
        assert len(cancel_btn.callback_data.encode("utf-8")) <= 64
        assert cancel_btn.callback_data != f"addpack:cancel:{long_pack_name}"
        assert len(sticker_commands._CANCEL_TOKENS) == 1

        # Trigger cancellation via addpack_callback using the token callback_data.
        query = _CallbackQuery(
            user_id=42,
            data=cancel_btn.callback_data,
            message=upd.message.sent_messages[0],
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=query),
            SimpleNamespace(),
        )
        assert query.answers == [("Отменяю импорт...", {})]

        results = await asyncio.gather(
            *list(sticker_commands._BACKGROUND_TASKS),
            return_exceptions=True,
        )
        assert any(isinstance(res, asyncio.CancelledError) for res in results)
        return upd

    upd = asyncio.run(scenario())

    final_text, final_kwargs = upd.message.sent_messages[0].edit_calls[-1]
    assert final_text.startswith("⏹ <b>Импорт отменён</b>")
    assert f"<code>{long_pack_name}</code>" in final_text
    assert final_kwargs["reply_markup"] is None
    assert not sticker_commands._CANCEL_TOKENS
    assert not sticker_commands._ACTIVE_PACK_TASKS
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
    assert not sticker_commands._BACKGROUND_TASKS


def test_addpack_callback_cancels_mid_import_flushes_saved_and_handles_finished(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)
    monkeypatch.setattr(sticker_commands, "_PROGRESS_EDIT_INTERVAL_SECONDS", 60.0)

    reached_third = asyncio.Event()
    block_third = asyncio.Event()
    upserted_batches: list[list[dict]] = []

    stickers = [
        _make_sticker(file_id=f"cf_{i}", file_unique_id=f"cu_{i}", set_name="MidCancelPack")
        for i in range(5)
    ]

    async def fake_get_set(name: str):
        return SimpleNamespace(stickers=stickers)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        if file_id == "cf_2":
            reached_third.set()
            await block_third.wait()
        return f"img:{file_id}".encode(), "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(emotion="улыбка", text_on_sticker="")

    def fake_upsert(records):
        upserted_batches.append(list(records))
        return len(records)

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", fake_upsert)

    async def scenario():
        upd = _make_update(user_id=42, chat_id=-100, chat_type="supergroup")
        ctx = SimpleNamespace(
            args=["MidCancelPack"],
            bot=SimpleNamespace(get_sticker_set=fake_get_set),
        )
        await sticker_commands.addpack_command(upd, ctx)
        await reached_third.wait()

        # Cancel mid-import after 2 stickers were saved to SQLite.
        cancel_q = _CallbackQuery(
            user_id=42,
            data="addpack:cancel:MidCancelPack",
            message=upd.message.sent_messages[0],
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=cancel_q),
            SimpleNamespace(),
        )
        assert cancel_q.answers == [("Отменяю импорт...", {})]

        # A second immediate click while cancelling must NOT abort cleanup.
        dup_q = _CallbackQuery(
            user_id=42,
            data="addpack:cancel:MidCancelPack",
            message=upd.message.sent_messages[0],
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=dup_q),
            SimpleNamespace(),
        )
        assert dup_q.answers == [("Отменяю импорт...", {})]

        results = await asyncio.gather(
            *list(sticker_commands._BACKGROUND_TASKS),
            return_exceptions=True,
        )
        assert len(results) == 1
        assert isinstance(results[0], asyncio.CancelledError)

        # Clicking cancel after import already finished reports finished cleanly.
        late_q = _CallbackQuery(
            user_id=42,
            data="addpack:cancel:MidCancelPack",
            message=upd.message.sent_messages[0],
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=late_q),
            SimpleNamespace(),
        )
        assert late_q.answers == [("Импорт уже завершён.", {})]
        return upd

    upd = asyncio.run(scenario())

    # The 2 already-captioned stickers were flushed to Qdrant on cancel!
    assert len(upserted_batches) == 1
    assert [rec["file_id"] for rec in upserted_batches[0]] == ["cf_0", "cf_1"]
    assert state.count_learned_stickers() == 2

    final_text, final_kwargs = upd.message.sent_messages[0].edit_calls[-1]
    assert final_text.startswith("⏹ <b>Импорт отменён</b>")
    assert "<code>[▰▰▰▰▱▱▱▱▱▱] 2/5</code>" in final_text
    assert "Сохранено: <b>2</b>" in final_text
    assert "Всего выученных стикеров: <b>2</b>" in final_text
    assert final_kwargs["reply_markup"] is None
    assert not sticker_commands._ACTIVE_PACK_TASKS
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
    assert not sticker_commands._CANCEL_TOKENS
    assert not sticker_commands._BACKGROUND_TASKS


def test_addpack_callback_denies_non_owner_and_bots(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)

    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_get_set(name: str):
        started.set()
        await release.wait()
        return SimpleNamespace(stickers=[])

    async def scenario():
        upd = _make_update(user_id=42, chat_id=-100, chat_type="supergroup")
        ctx = SimpleNamespace(
            args=["OwnerOnlyPack"],
            bot=SimpleNamespace(get_sticker_set=gated_get_set),
        )
        await sticker_commands.addpack_command(upd, ctx)
        await started.wait()

        # Non-owner human is denied with alert and cannot cancel the task.
        stranger_q = _CallbackQuery(user_id=999, data="addpack:cancel:OwnerOnlyPack")
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=stranger_q),
            SimpleNamespace(),
        )
        assert stranger_q.answers == [("Только для владельца.", {"show_alert": True})]

        # Bot user is also denied even with matching user_id.
        bot_q = _CallbackQuery(
            user_id=42,
            is_bot=True,
            data="addpack:cancel:OwnerOnlyPack",
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=bot_q),
            SimpleNamespace(),
        )
        assert bot_q.answers == [("Только для владельца.", {"show_alert": True})]

        # Malformed callback data returns an alert and does not cancel.
        bad_q = _CallbackQuery(user_id=42, data="addpack:cancel:")
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=bad_q),
            SimpleNamespace(),
        )
        assert bad_q.answers == [("Некорректные данные.", {"show_alert": True})]

        # Task must still be alive and not cancelled!
        task = sticker_commands._ACTIVE_PACK_TASKS["owneronlypack"]
        assert not task.done()
        assert not task.cancelling()

        release.set()
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))

    asyncio.run(scenario())
    assert not sticker_commands._ACTIVE_PACK_TASKS
    assert not sticker_commands._ACTIVE_PACK_IMPORTS


def test_addpack_cancel_survives_qdrant_flush_error(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)
    monkeypatch.setattr(sticker_commands, "_PROGRESS_EDIT_INTERVAL_SECONDS", 60.0)

    reached_second = asyncio.Event()
    block_second = asyncio.Event()

    stickers = [
        _make_sticker(file_id="qf_0", file_unique_id="qu_0", set_name="FlushFailPack"),
        _make_sticker(file_id="qf_1", file_unique_id="qu_1", set_name="FlushFailPack"),
    ]

    async def fake_get_set(name: str):
        return SimpleNamespace(stickers=stickers)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        if file_id == "qf_1":
            reached_second.set()
            await block_second.wait()
        return b"webp", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(emotion="мем", text_on_sticker="")

    def broken_upsert(records):
        raise RuntimeError("qdrant unavailable during cancel")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", broken_upsert)

    async def scenario():
        upd = _make_update(user_id=42, chat_id=42, chat_type="private")
        ctx = SimpleNamespace(
            args=["FlushFailPack"],
            bot=SimpleNamespace(get_sticker_set=fake_get_set),
        )
        await sticker_commands.addpack_command(upd, ctx)
        await reached_second.wait()

        cancel_q = _CallbackQuery(
            user_id=42,
            data="addpack:cancel:FlushFailPack",
            message=upd.message.sent_messages[0],
        )
        await sticker_commands.addpack_callback(
            SimpleNamespace(callback_query=cancel_q),
            SimpleNamespace(),
        )
        await asyncio.gather(
            *list(sticker_commands._BACKGROUND_TASKS),
            return_exceptions=True,
        )
        return upd

    upd = asyncio.run(scenario())
    final_text, final_kwargs = upd.message.sent_messages[0].edit_calls[-1]
    assert final_text.startswith("⏹ <b>Импорт отменён</b>")
    assert "Сохранено: <b>1</b>" in final_text
    assert "Qdrant" in final_text
    assert final_kwargs["reply_markup"] is None
    assert state.count_learned_stickers() == 1
    assert not sticker_commands._ACTIVE_PACK_TASKS
    assert not sticker_commands._ACTIVE_PACK_IMPORTS


def test_addpack_respects_max_cap_and_throttle_and_handles_get_set_error(
    isolated_db, monkeypatch
):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_MAX_STICKERS", 2)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.25)

    sleep_calls: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float):
        sleep_calls.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(sticker_commands.asyncio, "sleep", fake_sleep)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        return b"webp", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(emotion="мем", text_on_sticker="")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(
        sticker_commands.stickers_store,
        "upsert_stickers",
        lambda recs: len(recs),
    )

    four_stickers = [
        _make_sticker(file_id=f"f{i}", file_unique_id=f"u{i}", set_name="BigPack")
        for i in range(4)
    ]

    async def get_big_pack(name: str):
        assert name == "BigPack"
        return SimpleNamespace(stickers=four_stickers)

    async def scenario():
        ctx = SimpleNamespace(
            args=["BigPack"],
            bot=SimpleNamespace(get_sticker_set=get_big_pack),
        )
        upd = _make_update(user_id=42, chat_id=-100, chat_type="supergroup")
        await sticker_commands.addpack_command(upd, ctx)
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))

        # Error from get_sticker_set updates status message and clears active lock.
        async def boom_set(name):
            raise RuntimeError("Stickerset_invalid")

        upd_err = _make_update(user_id=42, chat_id=42, chat_type="private")
        await sticker_commands.addpack_command(
            upd_err,
            SimpleNamespace(
                args=["MissingPack"],
                bot=SimpleNamespace(get_sticker_set=boom_set),
            ),
        )
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))
        return upd, upd_err

    upd, upd_err = asyncio.run(scenario())

    # 2 stickers processed -> exactly 1 inter-call throttle sleep (between #1 and #2).
    assert sleep_calls == [0.25]
    assert state.count_learned_stickers() == 2
    final_ok, final_ok_kwargs = upd.message.sent_messages[0].edit_calls[-1]
    assert final_ok_kwargs["reply_markup"] is None
    assert "Добавлено: <b>2</b>" in final_ok
    assert "первые 2 из 4" in final_ok

    final_err, final_err_kwargs = upd_err.message.sent_messages[0].edit_calls[-1]
    assert final_err_kwargs["reply_markup"] is None
    assert "Не удалось загрузить стикерпак" in final_err
    assert "<code>MissingPack</code>" in final_err
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
    assert not sticker_commands._ACTIVE_PACK_TASKS


def test_addpack_handles_empty_pack_and_qdrant_batch_failure(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    monkeypatch.setattr(sticker_commands, "_ADDPACK_THROTTLE_SECONDS", 0.0)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        return b"webp", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        return _sample_caption(emotion="мем", text_on_sticker="")

    def broken_upsert(records):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)
    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", fake_caption)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", broken_upsert)

    async def get_empty(name: str):
        return SimpleNamespace(stickers=[])

    async def get_one(name: str):
        return SimpleNamespace(stickers=[_make_sticker(file_id="f_q", file_unique_id="u_q")])

    async def scenario():
        upd_empty = _make_update(user_id=42, chat_id=42, chat_type="private")
        await sticker_commands.addpack_command(
            upd_empty,
            SimpleNamespace(args=["EmptyPack"], bot=SimpleNamespace(get_sticker_set=get_empty)),
        )
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))

        upd_q = _make_update(user_id=42, chat_id=42, chat_type="private")
        await sticker_commands.addpack_command(
            upd_q,
            SimpleNamespace(args=["OnePack"], bot=SimpleNamespace(get_sticker_set=get_one)),
        )
        await asyncio.gather(*list(sticker_commands._BACKGROUND_TASKS))
        return upd_empty, upd_q

    upd_empty, upd_q = asyncio.run(scenario())

    empty_text, empty_kwargs = upd_empty.message.sent_messages[0].edit_calls[-1]
    assert "пуст" in empty_text
    assert empty_kwargs["reply_markup"] is None
    assert state.count_learned_stickers() == 1
    q_text, q_kwargs = upd_q.message.sent_messages[0].edit_calls[-1]
    assert q_kwargs["reply_markup"] is None
    assert "Добавлено: <b>1</b>" in q_text
    assert "Qdrant" in q_text
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
    assert not sticker_commands._ACTIVE_PACK_TASKS
