"""What every tool's command line shares: exit codes, the parser and error output."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import NoReturn

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130

# Titles of the argument groups, in the order the help shows them.
INPUT, OPTIONAL_INPUT, PROCESSING, OUTPUT = "Input (required)", "Optional input", "Processing", "Output"


class UsageError(Exception):
    """The command line is wrong; main() prints the message and returns EXIT_USAGE."""


class ToolParser(argparse.ArgumentParser):
    """A parser whose options live in titled groups, whose errors are UsageErrors and whose help is boxed."""

    def __init__(self, *args, examples: Sequence[str] = (), **kwargs):
        super().__init__(*args, add_help=False, allow_abbrev=False, **kwargs)
        self.examples = list(examples)

    def print_help(self, file=None) -> None:
        from rich.console import Console

        from audio_tool.common.help import render_tool_help

        render_tool_help(self, self.examples, Console(file=file or sys.stdout))

    def error(self, message: str) -> NoReturn:  # argparse would exit; main() returns 2 instead
        raise UsageError(f"{message} (try '{self.prog} --help')")

    def add_help_flag(self, group: argparse._ArgumentGroup) -> None:
        group.add_argument("-h", "--help", action="help", help="Show this help")


def eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
