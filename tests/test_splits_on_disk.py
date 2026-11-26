"""Confere os splits realmente salvos pelos experimentos (pula se ainda não existirem)."""

from pathlib import Path

import numpy as np
import pytest

SPLIT_FILES = sorted(Path("results").glob("**/raw/*/splits.npz"))


@pytest.mark.parametrize("path", SPLIT_FILES, ids=[str(p) for p in SPLIT_FILES])
def test_saved_split_is_consistent(path):
    d = np.load(path)
    keep = d["keep"]
    assert keep.shape[1] == len(d["pool_idx"]) == len(d["y_pool"])
    assert (keep.sum(axis=0) == keep.shape[0] // 2).all()
    assert len(np.unique(d["pool_idx"])) == len(d["pool_idx"])
    if "purchase" in str(path):  # pool e teste saem do mesmo arquivo: não podem se sobrepor
        assert len(np.intersect1d(d["pool_idx"], d["test_idx"])) == 0
