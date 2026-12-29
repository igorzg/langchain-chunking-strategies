"""Unit tests for YAML dataset configuration reading/writing."""

from pathlib import Path

from chunking_core.configfile import ConfigFile


def test_write_then_read_yaml_roundtrip(tmp_path):
    data = {"name": "demo", "queries": [{"query_id": "q1", "grade": 3}]}
    path = ConfigFile.write(data, tmp_path / "queries.yaml")
    assert path.is_file()
    assert ConfigFile.read(path) == data
    assert "queries:" in path.read_text(encoding="utf-8")


def test_write_json_when_suffix_is_json(tmp_path):
    path = ConfigFile.write({"a": 1}, tmp_path / "queries.json")
    assert path.read_text(encoding="utf-8").lstrip().startswith("{")


def test_read_accepts_json_and_yml(tmp_path):
    json_path = tmp_path / "a.json"
    json_path.write_text('{"name": "x"}', encoding="utf-8")
    assert ConfigFile.read(json_path) == {"name": "x"}
    yml_path = tmp_path / "b.yml"
    yml_path.write_text("name: y\n", encoding="utf-8")
    assert ConfigFile.read(yml_path) == {"name": "y"}


def test_resolve_prefers_yaml_then_yml_then_json(tmp_path):
    (tmp_path / "queries.json").write_text("{}", encoding="utf-8")
    assert ConfigFile.resolve(tmp_path, "queries").name == "queries.json"

    (tmp_path / "queries.yml").write_text("queries: []\n", encoding="utf-8")
    assert ConfigFile.resolve(tmp_path, "queries").name == "queries.yml"

    (tmp_path / "queries.yaml").write_text("queries: []\n", encoding="utf-8")
    assert ConfigFile.resolve(tmp_path, "queries").name == "queries.yaml"


def test_resolve_missing_returns_yaml_path(tmp_path):
    resolved = ConfigFile.resolve(tmp_path, "queries")
    assert resolved.name == "queries.yaml"
    assert not resolved.exists()


def test_is_yaml_and_json_helpers():
    assert ConfigFile.is_yaml(Path("x.yaml")) and ConfigFile.is_yaml(Path("x.YML"))
    assert ConfigFile.is_json(Path("x.json"))
    assert not ConfigFile.is_yaml(Path("x.json"))
