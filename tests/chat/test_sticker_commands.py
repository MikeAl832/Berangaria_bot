import asyncio
from types import SimpleNamespace

import pytest

from berangaria.chat import sticker_commands
from berangaria.core import state


class _StatusMessage:
    def __init__(self, text: str):
        self.text = text
        self.edits: list[str] = []

    async def edit_text(self, text: str, **kwargs):
        self.text = text
        self.edits.append(text)
        return self


class _Message:
    def __init__(self, *, reply_to_message=None):
        self.reply_to_message = reply_to_message
        self.replies: list[tuple[str, dict]] = []
        self.sent_messages: list[_StatusMessage] = []

    async def reply_text(self, text: str, **kwargs):
        self.replies.append((text, kwargs))
        msg = _StatusMessage(text)
        self.sent_messages.append(msg)
        return msg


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
):
    reply_msg = (
        SimpleNamespace(sticker=reply_sticker)
        if reply_sticker is not None
        else None
    )
    return SimpleNamespace(
        message=_Message(reply_to_message=reply_msg),
        effective_user=SimpleNamespace(id=user_id, first_name="Tester", is_bot=is_bot),
        effective_chat=SimpleNamespace(id=chat_id, type=chat_type),
    )


def _sample_caption(*, emotion: str = "смех", text_on_sticker: str = "ОРУ"):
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
        "description": "Кот громко смеётся.",
    }


@pytest.fixture(autouse=True)
def _clean_sticker_command_globals():
    sticker_commands._ACTIVE_PACK_IMPORTS.clear()
    sticker_commands._BACKGROUND_TASKS.clear()
    yield
    sticker_commands._ACTIVE_PACK_IMPORTS.clear()
    for task in list(sticker_commands._BACKGROUND_TASKS):
        if not task.done():
            task.cancel()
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


def test_steal_static_sticker_in_group_persists_and_indexes(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    downloaded = []
    captioned = []
    upserted = []

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        downloaded.append((file_id, return_bytes, file_size))
        return b"RIFF\x00\x00\x00\x00WEBP", "image/webp"

    async def fake_caption(image_bytes, *, mime_type, emoji, set_name):
        captioned.append((image_bytes, mime_type, emoji, set_name))
        return _sample_caption(emotion="восторг", text_on_sticker="КЛАСС")

    def fake_upsert(records):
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
    )

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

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

    reply_text = update.message.replies[0][0]
    assert "восторг" in reply_text
    assert "КЛАСС" in reply_text
    assert "1" in reply_text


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
    reply_text = update.message.replies[0][0]
    assert "удивление" in reply_text
    assert "Текст:" not in reply_text


def test_steal_animated_without_thumbnail_explains_unavailable(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)
    sticker = _make_sticker(is_animated=True, thumbnail=None)
    update = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=sticker)

    asyncio.run(sticker_commands.steal_command(update, SimpleNamespace()))

    assert "превью" in update.message.replies[0][0].lower()
    assert state.count_learned_stickers() == 0


def test_steal_handles_gemini_and_qdrant_errors_gracefully(isolated_db, monkeypatch):
    monkeypatch.setattr(sticker_commands, "OWNER_USER_ID", 42)

    async def fake_download(file_id, context, *, return_bytes=False, file_size=None):
        return b"webp-bytes", "image/webp"

    monkeypatch.setattr(sticker_commands, "download_media_as_base64", fake_download)

    # 1) Gemini returns None -> no DB write, clear message.
    async def gemini_none(*args, **kwargs):
        return None

    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", gemini_none)
    upd1 = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(upd1, SimpleNamespace()))
    assert "Gemini" in upd1.message.replies[0][0]
    assert state.count_learned_stickers() == 0

    # 2) Gemini succeeds, Qdrant fails -> saved in SQLite, graceful warning reply.
    async def gemini_ok(*args, **kwargs):
        return _sample_caption(emotion="грусть", text_on_sticker="")

    def qdrant_boom(records):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr(sticker_commands.vision, "caption_sticker_for_index", gemini_ok)
    monkeypatch.setattr(sticker_commands.stickers_store, "upsert_stickers", qdrant_boom)
    upd2 = _make_update(user_id=42, chat_id=42, chat_type="private", reply_sticker=_make_sticker())
    asyncio.run(sticker_commands.steal_command(upd2, SimpleNamespace()))

    assert state.count_learned_stickers() == 1
    assert "Qdrant" in upd2.message.replies[0][0]
    assert "грусть" in upd2.message.replies[0][0]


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

        # Returned promptly while background import is still waiting on gate!
        assert upd1.message.replies[0][0] == "📦 Загружаю стикерпак CoolPack..."
        assert len(sticker_commands._BACKGROUND_TASKS) == 1
        assert "coolpack" in sticker_commands._ACTIVE_PACK_IMPORTS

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

    final_text = upd1.message.sent_messages[0].edits[-1]
    assert "Добавлено: 2" in final_text
    assert "Пропущено: 1" in final_text
    assert "Ошибок: 2" in final_text
    assert "Всего выученных стикеров: 3" in final_text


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
    final_ok = upd.message.sent_messages[0].edits[-1]
    assert "Добавлено: 2" in final_ok
    assert "первые 2 из 4" in final_ok

    final_err = upd_err.message.sent_messages[0].edits[-1]
    assert "Не удалось загрузить стикерпак MissingPack" in final_err
    assert not sticker_commands._ACTIVE_PACK_IMPORTS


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

    assert "пуст" in upd_empty.message.sent_messages[0].edits[-1]
    assert state.count_learned_stickers() == 1
    q_text = upd_q.message.sent_messages[0].edits[-1]
    assert "Добавлено: 1" in q_text
    assert "Qdrant" in q_text
    assert not sticker_commands._ACTIVE_PACK_IMPORTS
