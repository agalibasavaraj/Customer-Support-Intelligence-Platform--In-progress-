from customer_support_intelligence import config
from customer_support_intelligence.config import Settings


def test_settings_load_project_env_without_exposing_or_mutating_key(
    tmp_path, monkeypatch
):
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=fictional-file-key\nGEMINI_MODEL=fictional-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    settings = Settings.from_environment()

    assert settings.gemini_api_key == "fictional-file-key"
    assert settings.gemini_model == "fictional-model"
    assert "fictional-file-key" not in repr(settings)
    assert "GEMINI_API_KEY" not in config.os.environ


def test_process_environment_overrides_project_env(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "GEMINI_API_KEY=fictional-file-key\nGEMINI_MODEL=fictional-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "fictional-process-key")
    monkeypatch.setenv("GEMINI_MODEL", "process-model")

    settings = Settings.from_environment()

    assert settings.gemini_api_key == "fictional-process-key"
    assert settings.gemini_model == "process-model"
