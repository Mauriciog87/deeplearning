#!/usr/bin/env python
"""
Script to create the SQLite database for RL Roulette.
This uses the Database class to create the schema if it doesn't exist.

Usage:
    python scripts/create_db.py [database_path]
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.database.models import Database


def main(db_path=None):
    db = Database(db_path)
    print(f"Database initialized at: {db.db_path}")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
