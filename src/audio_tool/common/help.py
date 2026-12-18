"""Boxed, colour-coded help screens, drawn from the same flag definitions the parsers use.

All text goes into rich Text objects, never markup strings: rich reads "[default: ...]"
in a markup string as a colour tag and drops it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from rich.box import ROUNDED
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

NAME, VALUE, DEFAULT, REQUIRED, TITLE, BORDER = "bold cyan", "yellow", "dim", "red", "bold", "dim"
MAX_WIDTH = 100  # longer comment lines are hard to read
_FRAME = 4  # the panel's two borders and their padding
_GAP = 2  # between the flag column and the comments


def _width(console: Console) -> int:
    return min(console.width, MAX_WIDTH)


def _box(console: Console, title: Text, body: Table | Text) -> None:
    console.print(Panel(body, title=title, title_align="left", box=ROUNDED, border_style=BORDER, width=_width(console)))


def _rows(rows: Sequence[tuple[Text, Text]], name_width: int) -> Table:
    table = Table.grid(padding=(0, _GAP, 0, 0), expand=True)
    table.add_column(width=name_width, no_wrap=True)
    table.add_column(ratio=1, overflow="fold")
    for name, comment in rows:
        table.add_row(name, comment)
    return table


def _name(action: argparse.Action) -> Text:
    if not action.option_strings:
        return Text(f"<{action.dest}...>", VALUE)
    text = Text(", ".join(action.option_strings), NAME)
    if action.nargs != 0:
        text.append(" ").append(str(action.metavar or action.dest.upper()), VALUE)
    return text


def _comment(action: argparse.Action, width: int) -> Text:
    """The help text, the choices and the default. The default moves to its own line rather than being split."""
    words, bracket, default = (action.help or "").partition("  [")
    if action.choices:
        words += f": {', '.join(map(str, action.choices))}"
    if bracket:
        default = f"[{default}"
    elif action.default not in (None, False, argparse.SUPPRESS) and action.option_strings:
        default = f"[default: {action.default}]"
    text = Text(words)
    if default:
        lines = text.wrap(Console(width=width), width) if width > 0 else []
        room = width - (len(lines[-1].plain.rstrip()) if lines else 0)
        text.append("  " if len(default) + 2 <= room else "\n").append(default, DEFAULT)
    return text


def _title(title: str | None) -> Text:
    text = Text(title or "", TITLE)
    text.highlight_words(["required"], REQUIRED)
    return text


def render_tool_help(parser: argparse.ArgumentParser, examples: Sequence[str], console: Console) -> None:
    groups = [(g.title, g._group_actions) for g in parser._action_groups if g._group_actions]
    names = [_name(a) for _, actions in groups for a in actions]
    name_width = max(n.cell_len for n in names)
    files = any(not a.option_strings for _, actions in groups for a in actions)

    console.print(Text(parser.description or ""), width=_width(console))
    usage = Text("\nUsage: ").append(parser.prog, NAME)
    if files:
        usage.append(" <files...>", VALUE)
    console.print(usage.append(" [flags]\n"), width=_width(console))
    for title, actions in groups:
        comment_width = _width(console) - _FRAME - name_width - _GAP
        rows = [(_name(a), _comment(a, comment_width)) for a in actions]
        _box(console, _title(title), _rows(rows, name_width))
    if examples:
        _box(console, _title("Examples"), Text("\n").join(Text(e) for e in examples))


def render_main_help(tools: Sequence[tuple[str, str]], version: str, console: Console) -> None:
    """`tools` are (name, summary) pairs."""
    console.print(Text("audio-tool", NAME).append(f" {version} - offline audio and subtitle tools", "default not bold"))
    usage = Text("Usage: ").append("audio-tool", NAME).append(" <tool> <files...>", VALUE).append(" [flags]\n")
    console.print(usage)
    rows = [(Text(name, NAME), Text(summary)) for name, summary in tools]
    _box(console, _title("Tools"), _rows(rows, max(len(name) for name, _ in tools) + 2))
    console.print(Text("Flags for one tool: ").append("audio-tool", NAME).append(" <tool>", VALUE).append(" --help", NAME))
