"""Unit tests for Settings and SettingsParser."""

import pytest

from chunking_core import Settings, SettingsParser


def make_parser(**kwargs) -> SettingsParser:
    return SettingsParser(prog="demo", description="demo parser", **kwargs)


def test_settings_defaults():
    settings = Settings()
    assert settings.mode == "chunk"
    assert settings.chunk_size is None
    assert settings.overlap is None
    assert settings.kinds is None
    assert settings.k == 5
    assert settings.split is None
    assert settings.show == 3
    assert settings.reset is True
    assert settings.extras == {}


def test_parser_keeps_prog_and_description():
    parser = make_parser()
    assert parser.parser.prog == "demo"
    assert parser.parser.description == "demo parser"


def test_parse_defaults_with_size_options():
    parser = make_parser(chunk_size=800, overlap=120, kinds=["markdown"])
    settings = parser.parse([])
    assert settings.mode == "chunk"
    assert settings.chunk_size == 800
    assert settings.overlap == 120
    assert settings.kinds == ["markdown"]
    assert settings.k == 5
    assert settings.show == 3
    assert settings.split is None
    assert settings.reset is True
    assert settings.extras == {}


def test_parse_all_shared_options():
    parser = make_parser(chunk_size=800, overlap=120)
    settings = parser.parse(
        [
            "--mode", "index",
            "--chunk-size", "500",
            "--overlap", "50",
            "--kinds", "markdown", "html",
            "--corpus", "/tmp/corpus",
            "--collection", "mycollection",
            "--k", "7",
            "--split", "test",
            "--show", "1",
            "--no-reset",
        ]
    )
    assert settings.mode == "index"
    assert settings.chunk_size == 500
    assert settings.overlap == 50
    assert settings.kinds == ["markdown", "html"]
    assert settings.corpus_dir == "/tmp/corpus"
    assert settings.collection == "mycollection"
    assert settings.k == 7
    assert settings.split == "test"
    assert settings.show == 1
    assert settings.reset is False
    assert settings.extras == {}


def test_size_options_omitted_when_not_configured():
    parser = make_parser()
    settings = parser.parse([])
    assert "chunk_size" not in vars(parser.parser.parse_args([]))
    assert settings.chunk_size is None
    assert settings.overlap is None


def test_strategy_specific_options_land_in_extras():
    parser = make_parser(chunk_size=800, overlap=120)
    parser.add_argument("--threshold", type=float, default=95.0)
    parsed = parser.parse(["--threshold", "90"])
    assert parsed.extras == {"threshold": 90.0}
    assert parsed.chunk_size == 800


def test_invalid_mode_is_rejected():
    parser = make_parser()
    with pytest.raises(SystemExit):
        parser.parse(["--mode", "bogus"])


def test_invalid_split_is_rejected():
    parser = make_parser()
    with pytest.raises(SystemExit):
        parser.parse(["--split", "validation"])


def test_pydantic_settings_reject_bad_values_at_construction():
    from chunking_core import Settings

    for kwargs in (
        {"mode": "bogus"},
        {"k": 0},
        {"show": -1},
        {"chunk_size": 0},
        {"overlap": -1},
        {"chunk_size": 100, "overlap": 100},
        {"split": "validation"},
    ):
        with pytest.raises(ValueError):
            Settings(**kwargs)


def test_validate_accepts_valid_settings():
    from chunking_core import Settings

    Settings(chunk_size=800, overlap=120, k=5, split="test").validate()
    Settings().validate()


def test_validate_catches_post_construction_mutation():
    from chunking_core import Settings

    settings = Settings(chunk_size=800, overlap=120)
    settings.overlap = 900  # mutation is allowed; explicit validate catches it
    with pytest.raises(ValueError):
        settings.validate()


def test_settings_is_a_pydantic_model():
    from pydantic import BaseModel

    from chunking_core import Settings

    assert isinstance(Settings(), BaseModel)
    assert set(Settings().model_dump()) >= {"mode", "chunk_size", "overlap", "k", "split"}
