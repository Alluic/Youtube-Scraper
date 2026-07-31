from pathlib import Path

import pytest

from youtube_digest.config import AppConfig, load_config, write_config


def test_config_round_trip(tmp_path: Path) -> None:
    config = AppConfig(
        data_dir=tmp_path,
        telegram_chat_id="-12345",
        performance_profile="fast",
        discovery_workers=4,
        caption_workers=2,
        include_channels=("Macro Channel",),
        exclude_keywords=("sports",),
    )
    path = write_config(config)

    loaded = load_config(path)

    assert loaded.data_dir == tmp_path.resolve()
    assert loaded.telegram_chat_id == "-12345"
    assert loaded.performance_profile == "fast"
    assert loaded.discovery_workers == 4
    assert loaded.caption_workers == 2
    assert loaded.include_channels == ("Macro Channel",)
    assert loaded.exclude_keywords == ("sports",)
    assert loaded.database_path == tmp_path / "digest.db"


def test_model_profiles() -> None:
    config = AppConfig(
        ollama_model="quality-model",
        analysis_model="fast-model",
        synthesis_model="synthesis-model",
    )

    assert config.models_for_profile("balanced") == (
        "fast-model",
        "synthesis-model",
    )
    assert config.models_for_profile("fast") == ("fast-model", "fast-model")
    assert config.models_for_profile("quality") == (
        "quality-model",
        "quality-model",
    )

    with pytest.raises(ValueError, match="Unknown performance profile"):
        config.models_for_profile("invalid")
