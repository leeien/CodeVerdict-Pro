"""External pytest checks, loaded only in the evaluator checkout."""

import re
from io import StringIO

import pytest
from rich import filesize
from rich.color import Color, ColorParseError
from rich.color_triplet import ColorTriplet
from rich.console import Console
from rich.markdown import Markdown
from rich.measure import Measurement
from rich.padding import Padding
from rich.style import Style
from rich.text import Text


@pytest.mark.parametrize(
    "document",
    [
        pytest.param("- [X] done\n- [ ] later\n- normal", id="inline"),
        pytest.param("- [x]\n  done\n- [ ]\n  later\n- normal", id="continuation"),
        pytest.param("- [x] done\n- [ ] later\n- normal\n\n[x]: /target", id="reference"),
    ],
)
def test_checklist(document):
    output = StringIO()
    Console(file=output, width=50, color_system=None).print(Markdown(document))
    rendered = output.getvalue()
    lines = [line.strip() for line in rendered.splitlines() if line.strip()]
    if len(lines) != 3:
        pytest.fail(f"Checklist rendering mismatch: {rendered!r}")
    done, later, normal = lines
    if not (
        done[0] in "☑✅🗹"
        and done[1:].strip() == "done"
        and later[0] in "☐□⬜"
        and later[1:].strip() == "later"
        and normal == "• normal"
    ):
        pytest.fail(f"Checklist rendering mismatch: {rendered!r}")


def test_windows():
    for text in ["a\nb\nc", "\nred\n\nblue\n", "\x1b[31mred\x1b[0m\nblue\n"]:
        actual = Text.from_ansi(text.replace("\n", "\r\n"))
        assert actual == Text.from_ansi(text)
        assert "blue" in actual.plain if "blue" in text else actual.plain == text


def test_links():
    output = StringIO()
    console = Console(
        file=output, force_terminal=True, color_system="truecolor", legacy_windows=False
    )
    text = Text("first link next")
    text.stylize("link https://one.test", 0, 10)
    text.stylize("bold", 2, 6)
    text.stylize("link https://two.test", 11, 15)
    console.print(text)
    rendered = output.getvalue()
    spans = re.findall(r"\x1b]8;([^;]*);([^\x1b]+)\x1b\\(.*?)\x1b]8;;\x1b\\", rendered)
    for url, expected in [("https://one.test", "first link"), ("https://two.test", "next")]:
        parts = [(params, body) for params, target, body in spans if target == url]
        # A single OSC 8 region and multiple segments sharing a stable ID are equivalent.
        if len(parts) > 1:
            assert len({params for params, _ in parts}) == 1
            assert re.search(r"(?:^|:)id=[^:]+", parts[0][0])
        content = "".join(body for _, body in parts)
        assert re.sub(r"\x1b\[[0-9;]*m", "", content) == expected
    assert "\x1b[1m" in rendered


def test_prefix():
    text = Text("界界cat")
    text.stylize("red", 0, 3)
    for prefix in ["", "c", "界"]:
        text.remove_prefix(prefix)
    assert text.plain == "界cat"
    assert [(s.start, s.end, s.style) for s in text.spans] == [(0, 2, "red")]


def test_hex():
    assert Color.parse("#3aF").triplet == (51, 170, 255)
    assert Style.parse("bold #0f2").color.triplet == (0, 255, 34)
    for invalid in ["#ggg", "#abcd"]:
        with pytest.raises(ColorParseError):
            Color.parse(invalid)


def test_binary():
    assert "binary" in filesize.__all__
    assert filesize.binary(1) == "1 byte"
    assert filesize.binary(1023) == "1,023 bytes"
    assert filesize.binary(1536, precision=2, separator="") == "1.50KiB"
    assert filesize.binary(1024**8) == "1.0 YiB"


def test_width():
    value = Measurement(2, 7)
    assert value.with_maximum(-5) == (0, 0)
    assert value.with_maximum(4) == (2, 4)
    assert value == (2, 7)


def test_padding():
    pad = Padding("item", (4, 2, 1, 6))
    assert (pad.horizontal, pad.vertical) == (8, 5)
    pad.left = 3
    assert pad.horizontal == 5
    with pytest.raises(AttributeError):
        pad.vertical = 9


def test_split():
    for value in ["", "a.b"]:
        for include in [True, False]:
            with pytest.raises(ValueError):
                Text(value).split("", include_separator=include)
    assert [part.plain for part in Text("a.b").split(".")] == ["a", "b"]


def test_contrast():
    black = ColorTriplet(0, 0, 0)
    white = ColorTriplet(255, 255, 255)
    gray = ColorTriplet(128, 128, 128)
    assert black.contrast_ratio(white) == pytest.approx(21)
    assert white.contrast_ratio(gray) == pytest.approx(3.94944, abs=0.0001)
    assert gray.contrast_ratio(white) == pytest.approx(white.contrast_ratio(gray))
    assert gray.contrast_ratio(gray) == pytest.approx(1)
