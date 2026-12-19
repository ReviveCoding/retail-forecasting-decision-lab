"""Public dataset paths should not depend on a developer's machine."""

from pathlib import Path

from src.config import load_pipeline_config


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"


def test_public_default_path_is_repository_relative(monkeypatch):
    monkeypatch.delenv("M5_DATA_PATH", raising=False)
    cfg = load_pipeline_config(DEFAULT_CONFIG)
    assert cfg["data"]["m5_path"] == "data/raw/m5-forecasting-accuracy.zip"
    for field in (
        "favorita_path",
        "rossmann_path",
        "olist_path",
        "instacart_path",
        "online_retail_ii_path",
    ):
        assert cfg["extensions"][field].startswith("data/external/")


def test_dataset_environment_override(monkeypatch, tmp_path):
    dataset_dir = tmp_path / "m5-extracted"
    monkeypatch.setenv("M5_DATA_PATH", str(dataset_dir))
    cfg = load_pipeline_config(DEFAULT_CONFIG)
    assert cfg["data"]["m5_path"] == str(dataset_dir)


def test_custom_yaml_path_wins_without_environment_override(monkeypatch, tmp_path):
    monkeypatch.delenv("M5_DATA_PATH", raising=False)
    custom = tmp_path / "custom.yaml"
    custom.write_text("data:\n  m5_path: data/custom/m5.zip\n", encoding="utf-8")
    cfg = load_pipeline_config(custom)
    assert cfg["data"]["m5_path"] == "data/custom/m5.zip"

def test_legacy_zip_path_precedes_current_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("M5_DATA_PATH", raising=False)
    for text in ("m5_zip_path: custom.zip", "data:\n  m5_zip_path: custom.zip"):
        config = tmp_path / "legacy.yaml"
        config.write_text(text, encoding="utf-8")
        assert load_pipeline_config(config)["data"]["m5_path"] == "custom.zip"
    monkeypatch.setenv("M5_DATA_PATH", "override.zip")
    assert load_pipeline_config(config)["data"]["m5_path"] == "override.zip"


def test_current_path_precedes_legacy_key(tmp_path, monkeypatch):
    monkeypatch.delenv("M5_DATA_PATH", raising=False)
    config = tmp_path / "mixed.yaml"
    config.write_text("data:\n  m5_zip_path: old.zip\n  m5_path: new.zip", encoding="utf-8")
    assert load_pipeline_config(config)["data"]["m5_path"] == "new.zip"
