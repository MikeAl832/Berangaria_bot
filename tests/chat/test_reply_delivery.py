import asyncio
from types import SimpleNamespace

from telegram.error import BadRequest

from berangaria.chat.outgoing_message import DeliveredMessage, OutgoingMessage
from berangaria.chat.reply_delivery import (
    DeliveryRuntime,
    deliver,
    deliver_addressed,
    deliver_multi,
)


class _Bot:
    def __init__(self, *, reject_quote: bool = False):
        self.calls = []
        self.reject_quote = reject_quote

    async def send_message(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_quote and len(self.calls) == 1:
            raise BadRequest("quote not found")
        return SimpleNamespace(message_id=700 + len(self.calls))


def _runtime(bot: _Bot) -> DeliveryRuntime:
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=100),
        message=SimpleNamespace(message_id=9, message_thread_id=None),
    )
    return DeliveryRuntime(
        update=update,
        context=SimpleNamespace(bot=bot),
        clean_reply=lambda text: text,
        is_parse_error=lambda error: "parse" in str(error).lower(),
        multi_message_delay_seconds=lambda *args, **kwargs: 0,
    )


def test_deliver_uses_reply_parameters_for_exact_quote():
    bot = _Bot()

    message_id = asyncio.run(
        deliver(
            "**Ответ**",
            42,
            None,
            _runtime(bot),
            quote="точные слова",
            quote_position=5,
        )
    )

    assert message_id == 701
    call = bot.calls[0]
    assert "reply_to_message_id" not in call
    assert call["parse_mode"] == "HTML"
    assert call["text"] == "<b>Ответ</b>"
    assert call["reply_parameters"].message_id == 42
    assert call["reply_parameters"].quote == "точные слова"
    assert call["reply_parameters"].quote_position == 5


def test_deliver_retries_as_whole_message_reply_when_quote_is_rejected():
    bot = _Bot(reject_quote=True)

    message_id = asyncio.run(
        deliver(
            "Ответ",
            42,
            None,
            _runtime(bot),
            quote="устаревшая цитата",
            quote_position=0,
        )
    )

    assert message_id == 702
    assert "reply_parameters" in bot.calls[0]
    assert "reply_parameters" not in bot.calls[1]
    assert bot.calls[1]["reply_to_message_id"] == 42
    assert bot.calls[1]["allow_sending_without_reply"] is True


def test_deliver_treats_status_message_not_modified_as_already_delivered():
    bot = _Bot()

    class _Status:
        message_id = 555

        def __init__(self):
            self.edit_calls = []
            self.deleted = False

        async def edit_text(self, text, **kwargs):
            self.edit_calls.append((text, kwargs))
            raise BadRequest(
                "Message is not modified: specified new message content is the same"
            )

        async def delete(self):
            self.deleted = True

    status = _Status()
    message_id = asyncio.run(deliver("Готовый ответ", 9, status, _runtime(bot)))

    assert message_id == 555
    assert len(status.edit_calls) == 1
    assert status.deleted is False
    assert bot.calls == []


def test_deliver_multi_preserves_all_bubble_message_ids_and_partial_receipts():
    bot = _Bot()

    receipts = asyncio.run(
        deliver_multi(
            ["Первый бабл", "Второй бабл", "Третий бабл"],
            9,
            None,
            _runtime(bot),
            target_sid=3,
        )
    )

    assert receipts == [
        DeliveredMessage("Первый бабл", 701, reply_mid=9, reply_sid=3),
        DeliveredMessage("Второй бабл", 702, reply_mid=None, reply_sid=None),
        DeliveredMessage("Третий бабл", 703, reply_mid=None, reply_sid=None),
    ]
    assert bot.calls[0]["reply_to_message_id"] == 9
    assert "reply_to_message_id" not in bot.calls[1]
    assert "reply_to_message_id" not in bot.calls[2]


def test_deliver_multi_partial_failure_returns_confirmed_delivered_messages():
    class _PartialBot(_Bot):
        async def send_message(self, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 2:
                raise RuntimeError("boom on bubble 2")
            return SimpleNamespace(message_id=800 + len(self.calls))

    bot = _PartialBot()
    receipts = asyncio.run(
        deliver_multi(["Один", "Два", "Три"], 9, None, _runtime(bot), target_sid=1)
    )

    assert receipts == [DeliveredMessage("Один", 801, reply_mid=9, reply_sid=1)]
    assert len(bot.calls) == 2


def test_deliver_addressed_matches_deliver_quote_rejection_fallback():
    bot = _Bot(reject_quote=True)

    receipts = asyncio.run(
        deliver_addressed(
            [OutgoingMessage("Ответ", 42, 2, quote="устаревшая цитата", quote_position=0)],
            None,
            _runtime(bot),
        )
    )

    assert receipts == [DeliveredMessage("Ответ", 702, reply_mid=42, reply_sid=2)]
    assert bot.calls[0]["reply_parameters"].message_id == 42
    assert bot.calls[0]["reply_parameters"].quote == "устаревшая цитата"
    assert "reply_parameters" not in bot.calls[1]
    assert bot.calls[1]["reply_to_message_id"] == 42
    assert bot.calls[1]["allow_sending_without_reply"] is True
