"""SQLite-backed export history for Beadloom."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

LATEST_SCHEMA_VERSION = 1


def default_history_path() -> Path:
    """Return the platform-appropriate per-user history database path."""
    configured_root = os.environ.get("XDG_DATA_HOME")
    data_root = Path(configured_root) if configured_root else Path.home() / ".local" / "share"
    return data_root / "beadloom" / "history.sqlite3"


@dataclass(frozen=True, slots=True)
class HistoryDraft:
    """One exported pattern before it receives a database id and timestamp."""

    source_path: str
    output_dir: str
    output_stem: str
    source_width: int
    source_height: int
    pixel_size: int
    grid_width: int
    grid_height: int
    occupied_width: int
    occupied_height: int
    bead_diameter_mm: float
    board_width_mm: float
    board_height_mm: float
    subject_width_mm: float
    subject_height_mm: float
    bead_count: int
    color_count: int
    adaptive_colors: bool
    dither: bool
    preserve_detail: bool
    subject_separation: bool
    subject_model: str
    cartoonized: bool
    alpha_threshold: int
    backend: str
    preview_path: str
    pattern_path: str | None
    csv_path: str
    json_path: str


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """One persisted export history row."""

    id: int
    created_at: str
    draft: HistoryDraft


def _migration_1_up(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE history_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL DEFAULT (
                strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
            ),
            source_path TEXT NOT NULL,
            output_dir TEXT NOT NULL,
            output_stem TEXT NOT NULL,
            source_width INTEGER NOT NULL CHECK (source_width > 0),
            source_height INTEGER NOT NULL CHECK (source_height > 0),
            pixel_size INTEGER NOT NULL CHECK (pixel_size > 0),
            grid_width INTEGER NOT NULL CHECK (grid_width > 0),
            grid_height INTEGER NOT NULL CHECK (grid_height > 0),
            occupied_width INTEGER NOT NULL CHECK (occupied_width >= 0),
            occupied_height INTEGER NOT NULL CHECK (occupied_height >= 0),
            bead_diameter_mm REAL NOT NULL CHECK (bead_diameter_mm > 0),
            board_width_mm REAL NOT NULL CHECK (board_width_mm > 0),
            board_height_mm REAL NOT NULL CHECK (board_height_mm > 0),
            subject_width_mm REAL NOT NULL CHECK (subject_width_mm >= 0),
            subject_height_mm REAL NOT NULL CHECK (subject_height_mm >= 0),
            bead_count INTEGER NOT NULL CHECK (bead_count >= 0),
            color_count INTEGER NOT NULL CHECK (color_count >= 0),
            adaptive_colors INTEGER NOT NULL CHECK (adaptive_colors IN (0, 1)),
            dither INTEGER NOT NULL CHECK (dither IN (0, 1)),
            preserve_detail INTEGER NOT NULL CHECK (preserve_detail IN (0, 1)),
            subject_separation INTEGER NOT NULL CHECK (subject_separation IN (0, 1)),
            subject_model TEXT NOT NULL,
            cartoonized INTEGER NOT NULL CHECK (cartoonized IN (0, 1)),
            alpha_threshold INTEGER NOT NULL CHECK (alpha_threshold BETWEEN 0 AND 255),
            backend TEXT NOT NULL CHECK (backend IN ('cpu', 'cuda')),
            preview_path TEXT NOT NULL,
            pattern_path TEXT,
            csv_path TEXT NOT NULL,
            json_path TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX history_records_created_at_idx ON history_records(created_at DESC, id DESC)"
    )


def _migration_1_down(connection: sqlite3.Connection) -> None:
    connection.execute("DROP INDEX IF EXISTS history_records_created_at_idx")
    connection.execute("DROP TABLE IF EXISTS history_records")


MIGRATIONS = {
    1: (_migration_1_up, _migration_1_down),
}


class HistoryRepository:
    """Create, migrate, and query Beadloom's local export history."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_history_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.migrate()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=3)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 3000")
        return connection

    def migrate(self, target_version: int = LATEST_SCHEMA_VERSION) -> None:
        """Atomically migrate the database up or down to a known version."""
        if not 0 <= target_version <= LATEST_SCHEMA_VERSION:
            raise ValueError(f"不支持的历史数据库版本：{target_version}")
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL DEFAULT (
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    )
                )
                """
            )
            row = connection.execute(
                "SELECT COALESCE(MAX(version), 0) AS version FROM schema_migrations"
            ).fetchone()
            current_version = int(row["version"])
            if current_version < target_version:
                for version in range(current_version + 1, target_version + 1):
                    MIGRATIONS[version][0](connection)
                    connection.execute(
                        "INSERT INTO schema_migrations(version) VALUES (?)",
                        (version,),
                    )
            elif current_version > target_version:
                for version in range(current_version, target_version, -1):
                    MIGRATIONS[version][1](connection)
                    connection.execute(
                        "DELETE FROM schema_migrations WHERE version = ?",
                        (version,),
                    )

    def add(self, draft: HistoryDraft) -> HistoryEntry:
        """Persist one successful export and return the inserted row."""
        columns = tuple(HistoryDraft.__dataclass_fields__)
        values = tuple(
            int(value) if isinstance(value, bool) else value
            for value in (getattr(draft, column) for column in columns)
        )
        placeholders = ", ".join("?" for _ in columns)
        with self._connect() as connection:
            cursor = connection.execute(
                f"INSERT INTO history_records ({', '.join(columns)}) VALUES ({placeholders})",
                values,
            )
            row = connection.execute(
                "SELECT * FROM history_records WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return self._entry(row)

    def recent(self, limit: int = 50) -> tuple[HistoryEntry, ...]:
        """Return newest exports first."""
        if not 1 <= limit <= 500:
            raise ValueError("历史记录条数必须在 1 到 500 之间")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM history_records ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return tuple(self._entry(row) for row in rows)

    @staticmethod
    def _entry(row: sqlite3.Row) -> HistoryEntry:
        return HistoryEntry(
            id=int(row["id"]),
            created_at=str(row["created_at"]),
            draft=HistoryDraft(
                source_path=str(row["source_path"]),
                output_dir=str(row["output_dir"]),
                output_stem=str(row["output_stem"]),
                source_width=int(row["source_width"]),
                source_height=int(row["source_height"]),
                pixel_size=int(row["pixel_size"]),
                grid_width=int(row["grid_width"]),
                grid_height=int(row["grid_height"]),
                occupied_width=int(row["occupied_width"]),
                occupied_height=int(row["occupied_height"]),
                bead_diameter_mm=float(row["bead_diameter_mm"]),
                board_width_mm=float(row["board_width_mm"]),
                board_height_mm=float(row["board_height_mm"]),
                subject_width_mm=float(row["subject_width_mm"]),
                subject_height_mm=float(row["subject_height_mm"]),
                bead_count=int(row["bead_count"]),
                color_count=int(row["color_count"]),
                adaptive_colors=bool(row["adaptive_colors"]),
                dither=bool(row["dither"]),
                preserve_detail=bool(row["preserve_detail"]),
                subject_separation=bool(row["subject_separation"]),
                subject_model=str(row["subject_model"]),
                cartoonized=bool(row["cartoonized"]),
                alpha_threshold=int(row["alpha_threshold"]),
                backend=str(row["backend"]),
                preview_path=str(row["preview_path"]),
                pattern_path=(None if row["pattern_path"] is None else str(row["pattern_path"])),
                csv_path=str(row["csv_path"]),
                json_path=str(row["json_path"]),
            ),
        )
