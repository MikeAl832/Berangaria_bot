"""Focused regression tests for berangaria.chat.reply_formatting."""

import pytest

from berangaria.chat.reply_formatting import (
    clean_reply,
    markdown_to_html,
    strip_markdown,
)

# ---------- markdown_to_html: URL & link protection ----------


def test_markdown_html_protects_bare_urls_with_underscores():
    assert (
        markdown_to_html("смотри https://example.com/a__b__c")
        == "смотри https://example.com/a__b__c"
    )
    assert (
        markdown_to_html("ссылка https://example.com/_foo_/_bar_ готова")
        == "ссылка https://example.com/_foo_/_bar_ готова"
    )
    assert (
        markdown_to_html("https://example.com/_a_/?x=1&y_z=2")
        == "https://example.com/_a_/?x=1&amp;y_z=2"
    )
    assert (
        markdown_to_html("<https://example.com/_foo_/_bar_>")
        == "&lt;https://example.com/_foo_/_bar_&gt;"
    )


def test_markdown_html_allows_formatting_around_bare_urls():
    assert (
        markdown_to_html("**https://example.com/a__b__c**")
        == "<b>https://example.com/a__b__c</b>"
    )
    assert (
        markdown_to_html("_https://example.com/a__b__c_")
        == "<i>https://example.com/a__b__c</i>"
    )
    assert (
        markdown_to_html("https://en.wikipedia.org/wiki/C++")
        == "https://en.wikipedia.org/wiki/C++"
    )
    assert (
        markdown_to_html("++https://example.com/a_b++")
        == "<u>https://example.com/a_b</u>"
    )
    assert (
        markdown_to_html("_foo_ https://example.com/_bar_ и https://example.com/_baz_")
        == "<i>foo</i> https://example.com/_bar_ и https://example.com/_baz_"
    )


def test_markdown_html_protects_markdown_link_urls_and_formats_labels():
    assert (
        markdown_to_html("[doc](https://example.com/_foo_/_bar_)")
        == '<a href="https://example.com/_foo_/_bar_">doc</a>'
    )
    assert (
        markdown_to_html("[**жирный** _курсив_](https://example.com/a__b__c)")
        == '<a href="https://example.com/a__b__c"><b>жирный</b> <i>курсив</i></a>'
    )
    assert (
        markdown_to_html("[`my_var`](https://example.com/_foo_)")
        == '<a href="https://example.com/_foo_"><code>my_var</code></a>'
    )
    assert (
        markdown_to_html("[https://a.com/x__y](https://b.com/z__w)")
        == '<a href="https://b.com/z__w">https://a.com/x__y</a>'
    )
    assert (
        markdown_to_html(
            "[Python](https://en.wikipedia.org/wiki/Python_(programming_language))"
        )
        == '<a href="https://en.wikipedia.org/wiki/Python_(programming_language)">Python</a>'
    )
    assert (
        markdown_to_html("**[doc](https://example.com/_a_)**")
        == '<b><a href="https://example.com/_a_">doc</a></b>'
    )


def test_markdown_html_does_not_misnest_unmatched_markers_across_link():
    assert (
        markdown_to_html("_foo [bar_](https://example.com/_x_)")
        == '_foo <a href="https://example.com/_x_">bar_</a>'
    )


# ---------- markdown_to_html: math, bullets, C++, inline boundaries ----------


def test_markdown_html_preserves_math_and_bullet_lists():
    assert markdown_to_html("2 * 3 * 4 = 24") == "2 * 3 * 4 = 24"
    assert markdown_to_html("2*3*4") == "2*3*4"
    assert markdown_to_html("2 ** 3 ** 4") == "2 ** 3 ** 4"
    assert markdown_to_html("* first\n* second\n* third") == "* first\n* second\n* third"
    assert markdown_to_html("* one *two* three") == "* one <i>two</i> three"


def test_markdown_html_preserves_cpp_and_operators():
    assert markdown_to_html("Я пишу на C++ и G++") == "Я пишу на C++ и G++"
    assert markdown_to_html("i++ и j++") == "i++ и j++"
    assert markdown_to_html("++i и ++j") == "++i и ++j"
    assert markdown_to_html("a ++ b ++ c") == "a ++ b ++ c"
    assert markdown_to_html("a || b || c") == "a || b || c"
    assert markdown_to_html("a __ b __ c") == "a __ b __ c"
    assert markdown_to_html("foo__bar__baz") == "foo__bar__baz"


def test_markdown_html_still_formats_valid_inline_markers():
    assert (
        markdown_to_html("*a* _b_ **c** __d__ ***e*** ___f___ ~~g~~ ||h|| ++i++")
        == "<i>a</i> <i>b</i> <b>c</b> <b>d</b> <b><i>e</i></b> <b><i>f</i></b> "
        "<s>g</s> <tg-spoiler>h</tg-spoiler> <u>i</u>"
    )
    assert markdown_to_html("(++акцент++)") == "(<u>акцент</u>)"
    assert (
        markdown_to_html("**hello *world* today**")
        == "<b>hello <i>world</i> today</b>"
    )
    assert markdown_to_html("* **bold** item") == "* <b>bold</b> item"


# ---------- strip_markdown ----------


def test_strip_markdown_preserves_urls_math_bullets_and_cpp():
    assert (
        strip_markdown("смотри https://example.com/a__b__c и https://example.com/_foo_/_bar_")
        == "смотри https://example.com/a__b__c и https://example.com/_foo_/_bar_"
    )
    assert (
        strip_markdown("[**doc**](https://example.com/_foo_/_bar_)")
        == "doc (https://example.com/_foo_/_bar_)"
    )
    assert strip_markdown("* item 1\n* item 2\n* item 3") == "* item 1\n* item 2\n* item 3"
    assert strip_markdown("2 * 3 * 4 = 24") == "2 * 3 * 4 = 24"
    assert strip_markdown("2*3*4") == "2*3*4"
    assert strip_markdown("2 ** 3 ** 4") == "2 ** 3 ** 4"
    assert strip_markdown("Я пишу на C++ и G++") == "Я пишу на C++ и G++"
    assert strip_markdown("`2 * 3 * 4 **raw** a_b_c`") == "2 * 3 * 4 **raw** a_b_c"


def test_strip_markdown_strips_valid_inline_and_block_markup():
    assert (
        strip_markdown(
            "> quote\n***bi*** ___bi2___ **bold** __bold2__ *it* _it2_ ~~s~~ ||sp|| ++u++"
        )
        == "quote\nbi bi2 bold bold2 it it2 s sp u"
    )


# ---------- _SILENCE_RE / clean_reply ----------


@pytest.mark.parametrize(
    "reply",
    ["?", "??", "???", "!", "!!", "!!!", "?!", "!?", "...?", "...!"],
)
def test_clean_reply_preserves_expressive_punctuation_only_replies(reply):
    assert clean_reply(reply) == reply


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        "...",
        "…",
        "(...)",
        "—",
        "молчу",
        "молчу!",
        "молчу?",
        "(молчит)",
        "промолчу...",
        "без комментариев!",
        "ничего не скажу",
        "ничего не отвечу",
        "воздержусь",
        "пропущу",
        "-empty",
        "(empty)",
    ],
)
def test_clean_reply_still_collapses_silence_placeholders(reply):
    assert clean_reply(reply) == ""
