"""Testes da divisão dos dados (não precisam dos datasets baixados)."""

import numpy as np
import pytest

from src.data import make_keep_matrix


def test_each_example_is_member_of_exactly_half_the_models():
    keep = make_keep_matrix(n_models=16, n_pool=1000, seed=0)
    assert keep.shape == (16, 1000)
    assert (keep.sum(axis=0) == 8).all()


def test_each_model_gets_about_half_the_pool():
    keep = make_keep_matrix(n_models=16, n_pool=40000, seed=0)
    frac = keep.mean(axis=1)
    assert np.all(np.abs(frac - 0.5) < 0.02)


def test_members_and_nonmembers_are_disjoint_and_cover_the_pool():
    keep = make_keep_matrix(n_models=4, n_pool=500, seed=1)
    for k in range(4):
        members, nonmembers = np.flatnonzero(keep[k]), np.flatnonzero(~keep[k])
        assert len(np.intersect1d(members, nonmembers)) == 0
        assert len(members) + len(nonmembers) == 500


def test_same_seed_gives_same_split_and_different_seed_differs():
    a = make_keep_matrix(8, 300, seed=0)
    assert np.array_equal(a, make_keep_matrix(8, 300, seed=0))
    assert not np.array_equal(a, make_keep_matrix(8, 300, seed=1))


def test_odd_number_of_models_is_rejected():
    with pytest.raises(ValueError):
        make_keep_matrix(3, 100, seed=0)
