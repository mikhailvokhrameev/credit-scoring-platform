"""Coordinate first-time initialization of local SQLite-backed services."""
import hashlib
import os
import tempfile
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import unquote, urlsplit

from filelock import FileLock
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


def sqlite_initialization_lock(uri):
    """Return a cross-process lock for a file-backed SQLite URI, otherwise a no-op."""
    try:
        url = make_url(uri)
    except ArgumentError:
        return nullcontext()
    database = url.database if url.get_backend_name() == 'sqlite' else None
    uri_mode = url.query.get('uri', '').lower() in ('true', '1')
    if not database or database == ':memory:' or (uri_mode and url.query.get('mode') == 'memory'):
        return nullcontext()
    if database.startswith('file:') and uri_mode:
        database = unquote(urlsplit(database).path)
    if database == ':memory:':
        return nullcontext()
    identity = str(Path(database).resolve())
    key = hashlib.sha256(identity.encode()).hexdigest()
    lock_root = Path('/tmp') if os.name == 'posix' else Path(tempfile.gettempdir())
    return FileLock(str(lock_root / f'credit-scoring-sqlite-{key}.lock'), timeout=60)
