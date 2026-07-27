import sqlite3

import pytest
from beadloom.history import HistoryDraft, HistoryRepository


def _draft() -> HistoryDraft:
    return HistoryDraft(
        source_path="/photos/source.png",
        output_dir="/exports",
        output_stem="sample",
        source_width=100,
        source_height=80,
        pixel_size=5,
        grid_width=20,
        grid_height=16,
        occupied_width=18,
        occupied_height=14,
        bead_diameter_mm=5.0,
        board_width_mm=100.0,
        board_height_mm=80.0,
        subject_width_mm=90.0,
        subject_height_mm=70.0,
        bead_count=200,
        color_count=12,
        adaptive_colors=True,
        dither=False,
        preserve_detail=True,
        subject_separation=True,
        subject_model="isnet-anime",
        cartoonized=False,
        alpha_threshold=64,
        backend="cuda",
        preview_path="/exports/sample.pixel.png",
        pattern_path="/exports/sample.pattern.png",
        csv_path="/exports/sample.grid.csv",
        json_path="/exports/sample.json",
    )


def test_history_repository_migrates_and_round_trips_export(tmp_path) -> None:
    database = tmp_path / "nested" / "history.sqlite3"
    repository = HistoryRepository(database)

    entry = repository.add(_draft())
    recent = repository.recent()

    assert database.exists()
    assert entry.id == 1
    assert recent == (entry,)
    assert recent[0].draft.adaptive_colors is True
    with sqlite3.connect(database) as connection:
        version = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        indexes = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    assert version == 1
    assert ("history_records_created_at_idx",) in indexes


def test_history_migration_can_roll_back_and_reapply(tmp_path) -> None:
    repository = HistoryRepository(tmp_path / "history.sqlite3")

    repository.migrate(0)
    with sqlite3.connect(repository.path) as connection:
        table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'history_records'"
        ).fetchone()
    assert table is None

    repository.migrate()
    repository.add(_draft())
    assert len(repository.recent()) == 1


def test_history_limit_is_validated(tmp_path) -> None:
    repository = HistoryRepository(tmp_path / "history.sqlite3")

    with pytest.raises(ValueError, match="历史记录条数"):
        repository.recent(0)
