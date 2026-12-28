"""Benchmark loaders.

Each loader turns an on-disk benchmark into a list of `Question`. The harness
never sees benchmark-specific shapes beyond this package.
"""

from __future__ import annotations

from t2sql.datasets.loader import DatasetError, load_dataset

__all__ = ["DatasetError", "load_dataset"]
