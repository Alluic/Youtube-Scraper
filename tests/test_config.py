from __future__ import annotations

import pytest

from youtube_digest.config import AppConfig, load_config, write_config


def test_write_and_load_roundtrip(tmp_path):
    config = AppConfig(
        data_dir=tmp_path,
        telegram_chat_id="-1001234",
        ollama_model="qwen3.5:9b",
        include_keywords=("macro", "fed"),
    )
    path = write_config(config)
    assert path.exists()

    loaded = load_config(path)
    assert loaded.telegram_chat_id == "-1001234"
    assert loaded.ollama_model == "qwen3.5:9b"
    assert loaded.include_keywords == ("macro", "fed")


def test_defaults(tmp_path):
    config = AppConfig(data_dir=tmp_path)
    assert config.ollama_model
    assert config.database_path == tmp_path / "digest.db"
    assert config.transcript_dir == tmp_path / "transcripts"


def test_validation_rejects_bad_values(tmp_path):
    with pytest.raises(ValueError):
        AppConfig(data_dir=tmp_path, discovery_workers=0)
    with pytest.raises(ValueError):
        AppConfig(data_dir=tmp_path, lookback_hours=0)
    with pytest.raises(ValueError):
        AppConfig(data_dir=tmp_path, ollama_model="")


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.toml")
