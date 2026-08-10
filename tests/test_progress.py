"""The progress bar.

The behaviour worth pinning down is that it renders differently when piped: a
carriage-return bar written to a log file produces one enormous unreadable line, which
makes an overnight run harder to debug rather than easier.
"""

import io

import pytest

from library.progress import Progress, _duration


class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_terminal_redraws_one_line():
    stream = FakeTerminal()
    bar = Progress(10, label="pruning", stream=stream)
    for i in range(1, 11):
        bar.update(i)
    bar.close()
    output = stream.getvalue()
    assert output.count("\r") == 11, "each update rewrites the same line"
    assert output.count("\n") == 1, "only the final close breaks the line"


def test_a_pipe_prints_periodic_lines_instead():
    stream = io.StringIO()  # not a tty
    bar = Progress(100, stream=stream, every=0.25)
    for i in range(1, 101):
        bar.update(i)
    bar.close()
    lines = [ln for ln in stream.getvalue().splitlines() if ln.strip()]
    assert "\r" not in stream.getvalue(), "no carriage returns in a log file"
    assert 3 <= len(lines) <= 7, f"a readable handful of lines, got {len(lines)}"


def test_the_bar_fills_as_work_completes():
    stream = FakeTerminal()
    bar = Progress(4, stream=stream, width=4)
    bar.update(1)
    quarter = stream.getvalue()
    bar.update(4)
    full = stream.getvalue()[len(quarter) :]
    assert "█·��·".replace("�", "·") in quarter or quarter.count("█") == 1
    assert full.count("█") == 4
    assert "100.0%" in full


def test_counts_and_suffix_are_shown():
    stream = FakeTerminal()
    Progress(10, stream=stream).update(3, "kept 2, superseded 1")
    out = stream.getvalue()
    assert "3/10" in out
    assert "kept 2, superseded 1" in out


def test_no_eta_until_there_is_something_to_extrapolate_from():
    stream = FakeTerminal()
    bar = Progress(1000, stream=stream)
    bar.update(1)
    assert "eta" not in stream.getvalue(), "one item of a thousand predicts nothing"


def test_zero_total_is_harmless():
    stream = FakeTerminal()
    bar = Progress(0, stream=stream)
    bar.update(0)
    bar.close()
    assert stream.getvalue() == ""


def test_progress_never_exceeds_the_total():
    stream = FakeTerminal()
    bar = Progress(5, stream=stream)
    bar.update(99)
    assert "100.0%" in stream.getvalue()


def test_context_manager_closes_the_line():
    stream = FakeTerminal()
    with Progress(3, stream=stream) as bar:
        bar.update(1)
    assert stream.getvalue().endswith("\n")


@pytest.mark.parametrize(
    "seconds,expected",
    [(5, "5s"), (65, "1m05s"), (3700, "1h01m"), (59.9, "59s")],
)
def test_durations_are_human_readable(seconds, expected):
    assert _duration(seconds) == expected
