"""Tests for GameConfig and load_config."""

from pathlib import Path

import pytest

from codenames.agents import AgentType
from codenames.config import GameConfig, load_config


def _write_config(path: Path, content: str) -> Path:
    config_file = path / "game.toml"
    config_file.write_text(content)
    return config_file


class TestLoadConfig:
    def test_loads_agent_types(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.red_spymaster == AgentType.dumb
        assert cfg.red_operative == AgentType.dumb
        assert cfg.blue_spymaster == AgentType.dumb
        assert cfg.blue_operative == AgentType.dumb

    def test_default_verbose_is_false(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.verbose is False

    def test_verbose_override(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[game]\nverbose = true\n\n[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.verbose is True

    def test_seed_none_by_default(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.seed is None

    def test_seed_set(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[game]\nseed = 99\n\n[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.seed == 99

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.toml")

    def test_returns_game_config_instance(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "dumb"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert isinstance(cfg, GameConfig)

    def test_load_project_game_toml(self) -> None:
        """Smoke test: the actual game.toml in the repository must load cleanly."""
        project_root = Path(__file__).parent.parent
        cfg = load_config(project_root / "configs" / "game.toml")
        assert isinstance(cfg, GameConfig)
        assert isinstance(cfg.red_spymaster, AgentType)
        assert isinstance(cfg.blue_operative, AgentType)

    def test_team_level_config_propagates_to_both_roles(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "llm"\nspymaster_model = "gpt-4o"\n\n[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.red_spymaster == AgentType.llm
        assert cfg.red_operative == AgentType.llm
        assert cfg.red_spymaster_config["spymaster_model"] == "gpt-4o"
        assert cfg.red_operative_config["spymaster_model"] == "gpt-4o"

    def test_role_override_changes_only_that_role(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "llm"\nspymaster_model = "gpt-4o"\n\n'
            '[red.spymaster]\nagent = "human"\n\n'
            '[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.red_spymaster == AgentType.human
        assert cfg.red_operative == AgentType.llm
        # Team-level keys still propagate to the overridden role.
        assert cfg.red_spymaster_config["spymaster_model"] == "gpt-4o"

    def test_role_override_can_override_keys(self, tmp_path: Path) -> None:
        cfg_file = _write_config(
            tmp_path,
            '[red]\nagent = "llm"\nspymaster_model = "gpt-4o"\n\n'
            '[red.operative]\nspymaster_model = "gpt-4o-mini"\n\n'
            '[blue]\nagent = "dumb"\n',
        )
        cfg = load_config(cfg_file)
        assert cfg.red_operative_config["spymaster_model"] == "gpt-4o-mini"
        assert cfg.red_spymaster_config["spymaster_model"] == "gpt-4o"
