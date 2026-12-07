"""Coordinate first-time initialization of local SQLite-backed services."""
from contextlib import nullcontext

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
    if not database or database == ':memory:':
        return nullcontext()
    return FileLock(f'{database}.init.lock', timeout=60)
