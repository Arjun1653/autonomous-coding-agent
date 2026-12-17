from coding_agent.config import AppSettings, load_config


def test_default_config_loads_when_file_is_missing(tmp_path):
    config = load_config(tmp_path / "missing.yaml")

    assert isinstance(config, AppSettings)
    assert config.models.local_model == "qwen2.5-coder:7b"


def test_workspace_config_loads():
    config = load_config("config.yaml")

    assert config.app.name == "Autonomous Coding Agent"
    assert config.agent.max_iterations == 10
    assert config.models.ollama_keep_alive == "10m"

