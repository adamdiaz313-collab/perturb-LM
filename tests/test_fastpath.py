import numpy as np
import pandas as pd
import pytest

from perturb_lm.fastpath import api, native, reference
from perturb_lm.modeling.phase3c import score_profile_queries

FILTERS = ["none", "exclude_same_plate", "exclude_same_well", "exclude_same_plate_and_well"]
BACKENDS = ["numpy", *(["cpp"] if native.available() else [])]


def _problem(seed, n_queries=40, n_candidates=90, n_labels=12, tied=False):
    rng = np.random.default_rng(seed)
    labels = rng.choice([f"t{i}" for i in range(n_labels)], size=n_candidates)
    candidates = pd.DataFrame(
        {
            "treatment": labels,
            "plate": rng.choice(["p0", "p1", "p2"], size=n_candidates),
            "well": rng.choice(["A01", "A02", "B01", "B02", "C03"], size=n_candidates),
            "batch": rng.choice(["b0", "b1"], size=n_candidates),
        }
    )
    pick = rng.integers(0, n_candidates, size=n_queries)
    queries = pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(n_queries)],
            "target_label": np.where(
                rng.random(n_queries) < 0.85, labels[pick], "absent-treatment"
            ),
            "plate": candidates["plate"].to_numpy()[pick],
            "well": candidates["well"].to_numpy()[pick],
            "batch": candidates["batch"].to_numpy()[pick],
        }
    )
    scores = rng.random((n_queries, n_candidates))
    if tied:
        scores = np.round(scores * 4) / 4  # many exact ties
    return queries, candidates, scores, labels


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("retrieval_filter", FILTERS)
@pytest.mark.parametrize("tied", [False, True])
def test_fast_scoring_equals_frozen_scorer(backend, retrieval_filter, tied):
    queries, candidates, scores, labels = _problem(seed=len(retrieval_filter), tied=tied)
    kwargs = dict(
        candidate_labels=labels,
        label_column="treatment",
        top_k=[1, 5, 10],
        mode="m",
        retrieval_filter=retrieval_filter,
    )
    frozen = score_profile_queries(queries, candidates, scores, **kwargs)
    fast = api.score_profile_queries_fast(queries, candidates, scores, backend=backend, **kwargs)
    pd.testing.assert_frame_equal(frozen, fast[frozen.columns], check_exact=False, rtol=1e-12)


def test_fast_scoring_rejects_nonfinite_scores():
    queries, candidates, scores, labels = _problem(seed=0)
    scores[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        api.score_profile_queries_fast(
            queries, candidates, scores, candidate_labels=labels, label_column="treatment",
            top_k=[1], mode="m", retrieval_filter="none", backend="numpy",
        )  # fmt: skip


@pytest.mark.skipif(not native.available(), reason="C++ kernels not built")
def test_cpp_bootstrap_is_thread_count_invariant_and_matches_numpy_distribution():
    values = np.random.default_rng(0).beta(0.5, 3.0, size=180)
    one = native.bootstrap_means(values, 50_000, seed=11, n_threads=1)
    many = native.bootstrap_means(values, 50_000, seed=11, n_threads=4)
    np.testing.assert_array_equal(one, many)
    numpy_draws = reference.bootstrap_means(values, 50_000, seed=11)
    assert one.mean() == pytest.approx(values.mean(), abs=5e-4)
    assert one.std() == pytest.approx(numpy_draws.std(), rel=0.03)
    assert one.std() == pytest.approx(values.std() / np.sqrt(len(values)), rel=0.03)


@pytest.mark.skipif(not native.available(), reason="C++ kernels not built")
def test_cpp_cluster_bootstrap_matches_numpy_distribution():
    rng = np.random.default_rng(1)
    cluster = np.repeat(np.arange(30), 6)
    values = rng.normal(size=30)[cluster] + 0.3 * rng.normal(size=len(cluster))
    cpp = native.cluster_bootstrap_means(values, cluster, 50_000, seed=3)
    ref = reference.cluster_bootstrap_means(values, cluster, 50_000, seed=3)
    assert cpp.mean() == pytest.approx(ref.mean(), abs=0.01)
    assert cpp.std() == pytest.approx(ref.std(), rel=0.03)


@pytest.mark.parametrize("backend", BACKENDS)
def test_cluster_intervals_are_wider_than_query_intervals_for_clustered_data(backend):
    rng = np.random.default_rng(2)
    cluster = np.repeat(np.arange(30), 6)
    values = rng.normal(size=30)[cluster] + 0.1 * rng.normal(size=len(cluster))
    _, q_low, q_high = api.bootstrap_interval(values, n_draws=20_000, seed=1, backend=backend)
    _, c_low, c_high = api.bootstrap_interval(
        values, n_draws=20_000, seed=1, backend=backend, clusters=cluster.astype(str)
    )
    assert (c_high - c_low) > 1.5 * (q_high - q_low)


def test_auto_backend_falls_back_to_numpy_without_library(monkeypatch, tmp_path):
    monkeypatch.setattr(native, "_library", None)
    monkeypatch.setattr(native, "_load_error", None)
    monkeypatch.setenv("PERTURB_LM_FAST_LIB", str(tmp_path / "missing.so"))
    assert api.resolve_backend("auto") == "numpy"
    with pytest.raises(RuntimeError, match="unavailable"):
        api.resolve_backend("cpp")
    monkeypatch.setattr(native, "_load_error", None)


def test_stable_seed_is_deterministic_and_label_sensitive():
    assert api.stable_seed("a", "b") == api.stable_seed("a", "b")
    assert api.stable_seed("a", "b") != api.stable_seed("b", "a")
