"""SQLite initialization locks share an identity across supported URI forms."""
import os

import pytest

from src.storage import sqlite_initialization_lock


def test_sqlite_aliases_use_same_lock(tmp_path):
    database = tmp_path / 'database with spaces.db'
    normal = f'sqlite:///{database}'
    uri = f'sqlite:///file:{str(database).replace(" ", "%20")}?uri=true'
    assert sqlite_initialization_lock(normal).lock_file == sqlite_initialization_lock(uri).lock_file


def test_lock_does_not_require_write_access_next_to_database(tmp_path):
    directory = tmp_path / 'readonly'
    directory.mkdir()
    directory.chmod(0o555)
    try:
        with sqlite_initialization_lock(f'sqlite:///{directory / "database.db"}'):
            assert not list(directory.iterdir())
    finally:
        directory.chmod(0o755)


def test_memory_database_requires_no_filesystem_lock():
    lock = sqlite_initialization_lock('sqlite:///file:memdb1?mode=memory&uri=true')
    with lock:
        pass


def test_memory_parameter_without_uri_mode_still_locks_disk_file(tmp_path):
    database = tmp_path / 'database.db'
    assert (sqlite_initialization_lock(f'sqlite:///{database}?mode=memory').lock_file
            == sqlite_initialization_lock(f'sqlite:///{database}').lock_file)


@pytest.mark.skipif(os.name != 'posix', reason='POSIX lock directory is shared across TMPDIR values')
def test_lock_identity_does_not_depend_on_process_temp_directory(tmp_path, monkeypatch):
    import tempfile
    uri = f'sqlite:///{tmp_path / "database.db"}'
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path / 'first'))
    first = sqlite_initialization_lock(uri).lock_file
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(tmp_path / 'second'))
    assert sqlite_initialization_lock(uri).lock_file == first
