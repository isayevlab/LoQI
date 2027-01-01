"""Check the published examples against the installed API without sampling."""

import ast
import inspect
import re
import shlex
from pathlib import Path

import pytest

import loqi
from loqi.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
GUIDES = ("README.md", "docs/inference.md", "app/README.md", "scripts/README.md", "data_processing/README.md")


def examples(language):
    for guide in GUIDES:
        source = (ROOT / guide).read_text(encoding="utf-8")
        for match in re.finditer(rf"^```{language}\n(.*?)^```", source, re.MULTILINE | re.DOTALL):
            line = source.count("\n", 0, match.start()) + 1
            yield f"{guide}:{line}", match[1]


def cli_examples():
    # Include piped input and command substitutions, without executing shell code.
    for location, block in examples("bash"):
        for line in block.replace("\\\n", " ").splitlines():
            tokens = list(shlex.shlex(line, posix=True, punctuation_chars="|>()"))
            if "loqi" in tokens:
                args = tokens[tokens.index("loqi") + 1 :]
                end = next((i for i, token in enumerate(args) if token in {">", "|", ")"}), len(args))
                yield pytest.param(args[:end], id=f"{location}-{args[0]}")


@pytest.mark.parametrize("args", cli_examples())
def test_cli_examples(args):
    build_parser().parse_args(args)


@pytest.mark.parametrize("block", [pytest.param(block, id=loc) for loc, block in examples("python")])
def test_python_examples(block):
    tree = ast.parse(block)
    imported = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "loqi":
            for name in node.names:
                assert name.name in loqi.__all__
                imported[name.asname or name.name] = getattr(loqi, name.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in imported:
            # Bind syntax nodes as placeholders for positional and keyword arguments.
            inspect.signature(imported[node.func.id]).bind(*node.args, **{kw.arg: kw.value for kw in node.keywords})
