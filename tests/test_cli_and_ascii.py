"""Tests for pure 7-bit ASCII visualizers and all 7 CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vitro_map.ascii_viz import assert_pure_ascii, render_summary_table
from vitro_map.cli import main


def test_assert_pure_ascii_rejects_unicode() -> None:
    assert assert_pure_ascii("hello +---+ |123|")
    with pytest.raises(ValueError):
        assert_pure_ascii("box \u2500 line")
    with pytest.raises(ValueError):
        assert_pure_ascii("angstrom \u00c5")


def test_summary_table_formatting() -> None:
    tbl = render_summary_table(["A", "Value"], [["x", "1.23"], ["long_name", "42"]])
    assert assert_pure_ascii(tbl)
    assert "+-----------+-------+" in tbl


@pytest.mark.parametrize(
    "argv",
    [
        ["simulate", "--box-size", "24", "--n-particles", "8", "--seed", "7"],
        ["reconstruct", "--box-size", "24", "--n-particles", "20", "--iterations", "2", "--seed", "11"],
        ["heterogeneity", "--box-size", "24", "--n-particles", "20", "--n-modes", "2", "--seed", "13"],
        ["fit-ligand", "--box-size", "24", "--n-orientations", "24", "--seed", "17"],
        ["calibrate", "--box-size", "24", "--seed", "19"],
        ["benchmark", "--box-size", "24", "--seed", "23"],
        ["demo", "--box-size", "24", "--n-particles", "20", "--seed", "29"],
    ],
)
def test_cli_subcommands_pure_ascii_and_json_export(
    argv: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_path = tmp_path / f"{argv[0]}.json"
    full_args = list(argv) + ["--json-out", str(json_path)]
    if argv[0] == "reconstruct":
        mrc_path = tmp_path / "out.mrc"
        full_args += ["--mrc-out", str(mrc_path)]
    code = main(full_args)
    assert code == 0
    captured = capsys.readouterr()
    assert assert_pure_ascii(captured.out)
    assert assert_pure_ascii(captured.err)
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["command"] == argv[0]
    if argv[0] == "reconstruct":
        assert (tmp_path / "out.mrc").exists()
