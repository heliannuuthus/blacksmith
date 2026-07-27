from pathlib import Path

from pytest import MonkeyPatch
from raster_recast.inference_worker import (
    configured_transformer_budget,
    recommended_transformer_budget,
)
from raster_recast.worker import worker_launch


def test_worker_launch_resolves_project_runtime(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    root = tmp_path / "fluxtext-worker"
    models = root / "models"
    source = root / "fluxtext-runtime" / "flux_text"
    python = root / ".venv" / "bin" / "python"
    models.mkdir(parents=True)
    source.mkdir(parents=True)
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setenv("RASTER_RECAST_WORKER_DIR", str(root))
    socket_path = tmp_path / "worker.sock"

    launch = worker_launch(socket_path)

    assert launch.working_directory == root
    assert launch.command[0] == str(python)
    assert "raster_recast.inference_worker" in launch.command
    assert str(socket_path) in launch.command


def test_recommended_transformer_budget_uses_available_10gb_vram() -> None:
    assert recommended_transformer_budget(total_vram_mb=10240, free_vram_mb=9500) == 5632


def test_recommended_transformer_budget_keeps_a_safe_low_vram_floor() -> None:
    assert recommended_transformer_budget(total_vram_mb=5500, free_vram_mb=4000) == 1200


def test_configured_transformer_budget_allows_an_explicit_override(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("RASTER_RECAST_VRAM_BUDGET_MB", "4096")

    assert configured_transformer_budget(total_vram_mb=10240, free_vram_mb=9500) == 4096
