"""Ensures the repo root is importable so `from src import ...` works in tests.

pytest adds the directory of the topmost ``conftest.py`` to ``sys.path``; placing
this file at the project root makes the ``src`` package importable regardless of
where pytest is invoked from.
"""
