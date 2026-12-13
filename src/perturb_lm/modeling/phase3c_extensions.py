"""Extensions to the strict Phase 3C text-to-morphology benchmark.

``perturb_lm.modeling.phase3c`` and ``scripts/run_phase3c_alignment.py`` are
checksum-frozen Benchmark V2 references (``tests/fixtures/benchmark_v2/
frozen_reference.json``). This module therefore does not edit them. It imports
their building blocks and calls them in the same order, so the five historical
modes produce identical per-query results (checked in
``tests/test_phase3c_extensions.py``), and adds:

* morphology-only reference modes (training centroids),
* a conjugate Normal-Inverse-Wishart projection with evidence-selected tightness,
* the existing PLS, CCA, and contrastive ``AlignmentEstimator`` methods,
* a ``held_out_gene`` split,
* paired differences against a morphology reference and per-mode availability.

The mathematics is documented in ``docs/tex/strict_path_extensions.tex``.
"""

from __future__ import annotations

import json
import warnings as warnings_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity

from perturb_lm.engineering.artifacts import git_metadata
from perturb_lm.fastpath import api as fastpath
from perturb_lm.modeling.bayesian_projection import (
    DEFAULT_LAMBDA_GRID,
    ConjugateNIWProjection,
)
from perturb_lm.modeling.phase3c import (
    ALLOWED_IDENTIFIER_STRIPPED_QUERY_FIELDS,
    PHASE3C_QUERY_CONDITION_VERSION,
    Phase3CSplit,
    _aggregate_checksum,
    _detect_feature_columns,
    _fixed_random_projection,
    _is_nonempty,
    _public_hash,
    _query_inventory_checksum,
    _tfidf_scores,
    build_identifier_stripped_query_table,
    filter_phase3c_labeled_profiles,
    make_phase3c_split,
    score_profile_queries,
    validate_identifier_stripped_text,
    write_phase3c_public_safe_summary,
)
from perturb_lm.modeling.preprocessing import MorphologyPreprocessor, _validate_ignored_output_path
from perturb_lm.modeling.text_encoder import TextEncoder, validate_embedding_matrix
from perturb_lm.sklearn_api.estimators import AlignmentEstimator

HISTORICAL_METHODS = (
    "random",
    "shuffled_label",
    "identifier_stripped_tfidf",
    "frozen_text_embeddings_unaligned",
    "frozen_text_embeddings_linear_projection",
)
CENTROID_METHODS = (
    "train_treatment_centroid_morphology",
    "train_query_text_centroid_morphology",
)
ALIGNMENT_METHODS = (
    "frozen_text_embeddings_bayesian_niw_projection",
    "frozen_text_embeddings_pls_projection",
    "frozen_text_embeddings_cca_projection",
    "frozen_text_embeddings_contrastive_projection",
    "frozen_text_embeddings_gradient_boosting_projection",
)
EXTENDED_METHODS = (*HISTORICAL_METHODS, *CENTROID_METHODS, *ALIGNMENT_METHODS)
REFERENCE_MODES = ("identifier_stripped_tfidf", "train_treatment_centroid_morphology")
EXTENDED_SPLIT_TYPES = (
    "held_out_plate",
    "held_out_well",
    "held_out_treatment",
    "held_out_batch",
    "held_out_gene",
)
DEFAULT_TOP_K = [1, 5, 10]
# 1,000 times the frozen runner's 200 draws. More draws reduce Monte Carlo error in
# the percentile endpoints; they do not narrow the interval itself.
DEFAULT_BOOTSTRAP_SAMPLES = 200_000
BOOTSTRAP_CHUNK_SIZE = 20_000


def make_extended_split(
    profiles: pd.DataFrame,
    *,
    split_type: str,
    seed: int = 0,
    treatment_column: str = "treatment",
    gene_column: str = "Metadata_gene",
) -> Phase3CSplit:
    """Frozen splits plus ``held_out_gene``.

    ``held_out_gene`` assigns whole genes (case-folded ``Metadata_gene``) to the
    test partition with the same 25% fraction and seeded shuffle as the frozen
    splits, so no CRISPR guide, ORF, or compound annotated to a test gene
    contributes training rows. Profiles without a gene annotation (for example
    negative controls) always stay in training and are reported in warnings.
    """

    if split_type != "held_out_gene":
        return make_phase3c_split(
            profiles, split_type=split_type, seed=seed, treatment_column=treatment_column
        )
    frame = profiles.copy()
    if gene_column not in frame.columns:
        raise ValueError(f"Missing split column for {split_type}: {gene_column}")
    gene_key = frame[gene_column].map(
        lambda value: str(value).strip().casefold() if _is_nonempty(value) else ""
    )
    annotated = gene_key != ""
    values = sorted(gene_key[annotated].unique())
    if len(values) < 2:
        frame["split"] = "unavailable"
        return Phase3CSplit(
            name=split_type,
            frame=frame,
            warnings=(f"{split_type} is unavailable because fewer than two genes exist.",),
        )
    rng = np.random.default_rng(seed)
    ordered = list(values)
    rng.shuffle(ordered)
    n_test = max(1, int(round(len(ordered) * 0.25)))
    test_genes = set(ordered[:n_test])
    frame["split"] = np.where(gene_key.isin(test_genes), "test", "train")
    warnings: list[str] = []
    n_unannotated = int((~annotated).sum())
    if n_unannotated:
        warnings.append(
            f"held_out_gene kept {n_unannotated} profiles without a {gene_column} "
            "annotation in training; they never appear as test queries."
        )
    train_genes = set(gene_key[(frame["split"] == "train") & annotated])
    if train_genes.intersection(test_genes):
        raise ValueError("Held-out gene split has train/test gene overlap.")
    train_treatments = set(frame.loc[frame["split"] == "train", treatment_column].astype(str))
    test_treatments = set(frame.loc[frame["split"] == "test", treatment_column].astype(str))
    if train_treatments.intersection(test_treatments):
        raise ValueError(
            "Held-out gene split places one treatment label in both partitions; "
            "check gene annotations for treatments with inconsistent genes."
        )
    return Phase3CSplit(name=split_type, frame=frame, warnings=tuple(warnings))


def run_phase3c_extended_alignment(
    profiles: pd.DataFrame,
    *,
    encoder: TextEncoder,
    split_type: str = "held_out_plate",
    retrieval_filter: str = "none",
    seed: int = 0,
    label_column: str = "treatment",
    feature_columns: list[str] | None = None,
    top_k: list[int] | None = None,
    alpha: float = 1.0,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    methods: list[str] | None = None,
    gene_column: str = "Metadata_gene",
    pls_components: int = 16,
    cca_components: int = 8,
    contrastive_epochs: int = 100,
    contrastive_hidden_dim: int = 32,
    contrastive_learning_rate: float = 0.01,
    contrastive_temperature: float = 0.1,
    niw_lambda_grid: tuple[float, ...] = DEFAULT_LAMBDA_GRID,
    niw_hyperprior: str = "flat",
    gbm_components: int = 32,
    gbm_max_iter: int = 200,
    gbm_learning_rate: float = 0.05,
    gbm_max_leaf_nodes: int = 15,
    gbm_l2_regularization: float = 1.0,
    scoring_backend: str = "auto",
    bootstrap_backend: str = "auto",
    bootstrap_unit: str = "query",
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Run the frozen strict comparison plus the extension modes.

    Every mode shares the split, train-only preprocessing, query inventory,
    candidate filter, relevance rule, and evaluability rule of
    ``run_phase3c_alignment``. ``alpha`` is the historical fixed ridge penalty.

    ``scoring_backend`` is ``"auto"``/``"cpp"``/``"numpy"`` for the fast scorer
    (tested equal to the frozen one) or ``"frozen"`` for the frozen scorer itself.
    ``bootstrap_unit`` is ``"query"`` (the frozen estimand) or
    ``"treatment_cluster"`` (resample whole treatments).
    """

    if scoring_backend not in {"frozen", *fastpath.BACKENDS}:
        raise ValueError("scoring_backend must be 'frozen', 'auto', 'cpp', or 'numpy'.")
    if bootstrap_unit not in {"query", "treatment_cluster"}:
        raise ValueError("bootstrap_unit must be 'query' or 'treatment_cluster'.")

    top_k = sorted(set(top_k or DEFAULT_TOP_K))
    methods = list(methods or EXTENDED_METHODS)
    unknown = sorted(set(methods) - set(EXTENDED_METHODS))
    if unknown:
        raise ValueError(f"Unknown Phase 3C methods: {unknown}")
    if "identifier_stripped_tfidf" not in methods:
        methods.insert(0, "identifier_stripped_tfidf")
    if split_type not in EXTENDED_SPLIT_TYPES:
        raise ValueError(f"Unsupported split_type: {split_type}")

    git = git_metadata(repo_root=Path(__file__).resolve().parents[3])
    labeled_profiles, population = filter_phase3c_labeled_profiles(
        profiles, label_column=label_column
    )
    if labeled_profiles.empty:
        raise ValueError("No profiles have non-missing treatment labels.")
    split = make_extended_split(
        labeled_profiles,
        split_type=split_type,
        seed=seed,
        treatment_column=label_column,
        gene_column=gene_column,
    )
    if "test" not in set(split.frame["split"].astype(str)):
        return {
            "split": split_type,
            "retrieval_filter": retrieval_filter,
            "status": "unavailable",
            **git,
            **{key: value for key, value in population.items() if key != "warnings"},
            "warnings": [*population["warnings"], *split.warnings],
        }

    # --- Identical to the frozen runner from here to the historical score matrices ---
    feature_columns = feature_columns or _detect_feature_columns(split.frame)
    if not feature_columns:
        raise ValueError("No morphology feature columns are available.")
    train = split.frame[split.frame["split"] == "train"].reset_index(drop=True)
    test = split.frame[split.frame["split"] == "test"].reset_index(drop=True)
    preprocessor = MorphologyPreprocessor().fit(
        train, feature_columns=feature_columns, fit_split="train"
    )
    train_y = preprocessor.transform(train)
    test_y = preprocessor.transform(test)
    all_queries = build_identifier_stripped_query_table(split.frame, label_column=label_column)
    query_lookup = all_queries.set_index("target_label")["query_text"].astype(str).to_dict()
    train_texts = [query_lookup[str(label)] for label in train[label_column].astype(str)]
    test_queries = test[["profile_id", label_column, "plate", "well", "batch"]].copy()
    test_queries["query_id"] = test_queries["profile_id"].map(
        lambda value: f"profile::{_public_hash(value)}"
    )
    test_queries["query_text"] = [
        query_lookup[str(label)] for label in test[label_column].astype(str)
    ]
    test_queries["target_label"] = test[label_column].astype(str).to_numpy()
    validate_identifier_stripped_text(test_queries, split.frame)

    train_x = encoder.encode(train_texts)
    test_x = encoder.encode(test_queries["query_text"].astype(str).tolist())
    validate_embedding_matrix(train_x, expected_dim=encoder.embedding_dimension)
    validate_embedding_matrix(test_x, expected_dim=encoder.embedding_dimension)

    candidate_texts = [query_lookup[str(label)] for label in test[label_column].astype(str)]
    tfidf_scores = _tfidf_scores(test_queries["query_text"].astype(str).tolist(), candidate_texts)
    rng = np.random.default_rng(seed)
    random_scores = rng.random((len(test_queries), len(test)))
    shuffled_labels = rng.permutation(test[label_column].astype(str).to_numpy())
    unaligned_scores = cosine_similarity(
        _fixed_random_projection(test_x, test_y.shape[1], seed=seed), test_y
    )
    projection = Ridge(alpha=alpha, fit_intercept=True)
    projection.fit(train_x, train_y)
    projected_scores = cosine_similarity(projection.predict(test_x), test_y)
    test_labels = test[label_column].astype(str).to_numpy()
    historical = {
        "random": (random_scores, test_labels),
        "shuffled_label": (tfidf_scores, shuffled_labels),
        "identifier_stripped_tfidf": (tfidf_scores, test_labels),
        "frozen_text_embeddings_unaligned": (unaligned_scores, test_labels),
        "frozen_text_embeddings_linear_projection": (projected_scores, test_labels),
    }
    # --- End of the frozen sequence ---

    extra_scores, unavailable, fit_metadata, method_warnings = _extension_scores(
        methods,
        train_x=train_x,
        test_x=test_x,
        train_y=train_y,
        test_y=test_y,
        train_labels=train[label_column].astype(str).to_numpy(),
        train_texts=np.asarray(train_texts, dtype=str),
        query_labels=test_queries["target_label"].astype(str).to_numpy(),
        query_texts=test_queries["query_text"].astype(str).to_numpy(),
        seed=seed,
        pls_components=pls_components,
        cca_components=cca_components,
        contrastive_epochs=contrastive_epochs,
        contrastive_hidden_dim=contrastive_hidden_dim,
        contrastive_learning_rate=contrastive_learning_rate,
        contrastive_temperature=contrastive_temperature,
        niw_lambda_grid=niw_lambda_grid,
        niw_hyperprior=niw_hyperprior,
        gbm_settings={
            "components": gbm_components,
            "max_iter": gbm_max_iter,
            "learning_rate": gbm_learning_rate,
            "max_leaf_nodes": gbm_max_leaf_nodes,
            "l2_regularization": gbm_l2_regularization,
        },
    )
    modes = {mode: value for mode, value in historical.items() if mode in methods}
    modes.update({mode: (scores, test_labels) for mode, scores in extra_scores.items()})

    frames = []
    for mode, (scores, labels) in modes.items():
        score_kwargs = dict(
            candidate_labels=labels,
            label_column=label_column,
            top_k=top_k,
            mode=mode,
            retrieval_filter=retrieval_filter,
        )
        if scoring_backend == "frozen":
            frame = score_profile_queries(test_queries, test, scores, **score_kwargs)
        else:
            frame = fastpath.score_profile_queries_fast(
                test_queries,
                test,
                scores,
                backend=scoring_backend,
                n_threads=n_threads,
                **score_kwargs,
            )
        frames.append(_mask_unavailable_queries(frame, unavailable.get(mode)))
    per_query = pd.concat(frames, ignore_index=True)
    query_treatment = dict(
        zip(test_queries["query_id"], test_queries["target_label"].astype(str), strict=True)
    )
    summary = summarize_extended_per_query(
        per_query,
        top_k=top_k,
        bootstrap_samples=bootstrap_samples,
        backend=bootstrap_backend,
        bootstrap_unit=bootstrap_unit,
        query_treatment=query_treatment,
        n_threads=n_threads,
    )

    reference = per_query[per_query["mode"] == "identifier_stripped_tfidf"]
    positive_counts = reference["n_positives"].astype(int)
    query_count = int(len(reference))
    evaluable = int((positive_counts > 0).sum())
    return {
        "split": split_type,
        "retrieval_filter": retrieval_filter,
        "status": "completed",
        **git,
        **{key: value for key, value in population.items() if key != "warnings"},
        "seed": seed,
        "train_profiles": int(len(train)),
        "test_profiles": int(len(test)),
        "train_treatments": int(train[label_column].nunique(dropna=True)),
        "test_treatments": int(test[label_column].nunique(dropna=True)),
        "feature_count": int(len(preprocessor.feature_columns_)),
        "text_embedding_dimension": int(encoder.embedding_dimension),
        "projection_type": "ridge_regression",
        "regularization_alpha": float(alpha),
        "preprocessing_fit_scope": preprocessor.fit_metadata_["fit_split"],
        "query_condition_version": PHASE3C_QUERY_CONDITION_VERSION,
        "query_model_visible_fields": list(ALLOWED_IDENTIFIER_STRIPPED_QUERY_FIELDS),
        "query_inventory_sha256": _query_inventory_checksum(test_queries),
        "query_count": query_count,
        "evaluable_query_count": evaluable,
        "nonevaluable_query_count": query_count - evaluable,
        "query_coverage": float(evaluable / query_count) if query_count else 0.0,
        "positive_count_histogram": {
            str(int(count)): int(frequency)
            for count, frequency in positive_counts.value_counts().sort_index().items()
        },
        "max_positive_count": int(positive_counts.max()) if len(positive_counts) else 0,
        "per_query": per_query,
        "summary": summary,
        "methods": list(modes),
        "mode_query_availability": {
            mode: float(1.0 - unavailable[mode].mean()) if mode in unavailable else 1.0
            for mode in modes
        },
        "alignment_fit_metadata": fit_metadata,
        "computation": {
            "scoring_backend": (
                "frozen"
                if scoring_backend == "frozen"
                else fastpath.resolve_backend(scoring_backend)
            ),
            "bootstrap_backend": fastpath.resolve_backend(bootstrap_backend),
            "bootstrap_unit": bootstrap_unit,
            "bootstrap_samples": int(bootstrap_samples),
        },
        "split_checksum": _aggregate_checksum(split.frame, split_column="split"),
        "warnings": [*population["warnings"], *split.warnings, *method_warnings],
    }


def summarize_extended_per_query(
    per_query: pd.DataFrame,
    *,
    top_k: list[int],
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    backend: str = "auto",
    bootstrap_unit: str = "query",
    query_treatment: dict[str, str] | None = None,
    n_threads: int | None = None,
) -> pd.DataFrame:
    """Point estimates plus paired differences against each reference mode.

    Percentile bootstrap of the mean, as in the frozen summary, with an added
    ``n_scored_queries`` column (evaluable queries the mode could actually score).
    Each row gets its own seed derived from (mode, comparison, metric), so rows
    do not depend on evaluation order. ``bootstrap_unit="treatment_cluster"``
    resamples whole treatments using ``query_treatment``.
    """

    if bootstrap_unit == "treatment_cluster" and query_treatment is None:
        raise ValueError("treatment_cluster bootstrap needs the query-to-treatment map.")

    def interval(frame: pd.DataFrame, values: np.ndarray, *labels: str):
        keep = np.isfinite(values)
        clusters = None
        if bootstrap_unit == "treatment_cluster":
            clusters = frame["query_id"].map(query_treatment).to_numpy()[keep]
        return fastpath.bootstrap_interval(
            values[keep],
            n_draws=bootstrap_samples,
            seed=fastpath.stable_seed(*labels),
            backend=backend,
            clusters=clusters,
            n_threads=n_threads,
        )

    metric_columns = [
        "average_precision",
        *[f"hit_at_{k}" for k in top_k],
        *[f"recall_at_{k}" for k in top_k],
        "same_plate_at_1",
        "same_well_at_1",
        "same_batch_at_1",
        "same_treatment_at_1",
    ]
    rows: list[dict[str, object]] = []
    for mode, group in per_query.groupby("mode", sort=False):
        evaluable = group[group["n_positives"] > 0]
        for metric in metric_columns:
            if metric not in group:
                continue
            values = evaluable[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            estimate, ci_low, ci_high = interval(evaluable, values, mode, "point", metric)
            rows.append(
                {
                    "mode": mode,
                    "comparison": "point_estimate",
                    "metric": metric,
                    "n_total_queries": int(len(group)),
                    "n_evaluable_queries": int(len(evaluable)),
                    "n_scored_queries": int(len(finite)),
                    "estimate": estimate,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                }
            )
    for reference_mode in REFERENCE_MODES:
        reference = per_query[per_query["mode"] == reference_mode]
        if reference.empty:
            continue
        for mode, group in per_query.groupby("mode", sort=False):
            if mode == reference_mode:
                continue
            merged = group.merge(reference, on="query_id", suffixes=("", "_reference"))
            evaluable = merged[
                (merged["n_positives"] > 0) & (merged["n_positives_reference"] > 0)
            ]
            for metric in metric_columns:
                ref_metric = f"{metric}_reference"
                if metric not in evaluable or ref_metric not in evaluable:
                    continue
                values = evaluable[metric].to_numpy(dtype=float) - evaluable[
                    ref_metric
                ].to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                estimate, ci_low, ci_high = interval(
                    evaluable, values, mode, reference_mode, metric
                )
                rows.append(
                    {
                        "mode": mode,
                        "comparison": f"paired_difference_vs_{reference_mode}",
                        "metric": metric,
                        "n_total_queries": int(len(merged)),
                        "n_evaluable_queries": int(len(evaluable)),
                        "n_scored_queries": int(len(finite)),
                        "estimate": estimate,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                    }
                )
    return pd.DataFrame(rows)


def write_phase3c_extended_summary(result: dict[str, Any], out: Path | str) -> None:
    """Write the frozen aggregate outputs plus an extension manifest (ignored paths only)."""

    path = Path(out)
    _validate_ignored_output_path(path)
    write_phase3c_public_safe_summary(result, path)
    payload = {
        "methods": result.get("methods", []),
        "mode_query_availability": result.get("mode_query_availability", {}),
        "alignment_fit_metadata": result.get("alignment_fit_metadata", {}),
        "reference_modes": list(REFERENCE_MODES),
        "computation": result.get("computation", {}),
        "warnings": result.get("warnings", []),
        "scientific_caution": (
            "Extension modes are proposed benchmark controls. Synthetic outputs are "
            "not biological retrieval evidence."
        ),
    }
    (path / "phase3c_extensions_manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    )


def _extension_scores(
    methods: list[str],
    *,
    train_x: np.ndarray,
    test_x: np.ndarray,
    train_y: np.ndarray,
    test_y: np.ndarray,
    train_labels: np.ndarray,
    train_texts: np.ndarray,
    query_labels: np.ndarray,
    query_texts: np.ndarray,
    seed: int,
    pls_components: int,
    cca_components: int,
    contrastive_epochs: int,
    contrastive_hidden_dim: int,
    contrastive_learning_rate: float,
    contrastive_temperature: float,
    niw_lambda_grid: tuple[float, ...],
    niw_hyperprior: str,
    gbm_settings: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any], list[str]]:
    """Score centroid references and extra alignment methods using training rows only."""

    scores: dict[str, np.ndarray] = {}
    unavailable: dict[str, np.ndarray] = {}
    metadata: dict[str, Any] = {}
    warnings: list[str] = []

    centroid_keys = {
        "train_treatment_centroid_morphology": (train_labels, query_labels, "treatment"),
        "train_query_text_centroid_morphology": (
            train_texts,
            query_texts,
            "permitted_query_text",
        ),
    }
    for mode, (train_keys, query_keys, key_name) in centroid_keys.items():
        if mode not in methods:
            continue
        mode_scores, missing = train_centroid_scores(train_y, train_keys, query_keys, test_y)
        if missing.all():
            warnings.append(
                f"{mode} was skipped: no test query has training profiles with the same "
                f"{key_name} under this split."
            )
            continue
        scores[mode] = mode_scores
        unavailable[mode] = missing
        metadata[mode] = {"lookup_key": key_name, "query_availability": float(1 - missing.mean())}

    if "frozen_text_embeddings_bayesian_niw_projection" in methods:
        niw = ConjugateNIWProjection(lambda_grid=tuple(niw_lambda_grid), hyperprior=niw_hyperprior)
        niw.fit(train_x, train_y)
        scores["frozen_text_embeddings_bayesian_niw_projection"] = cosine_similarity(
            niw.predict(test_x), test_y
        )
        metadata["frozen_text_embeddings_bayesian_niw_projection"] = niw.fit_metadata_
        warnings.extend(niw.fit_metadata_["warnings"])

    rank_bound = int(min(train_x.shape[0] - 1, train_x.shape[1], train_y.shape[1]))
    for mode, method, requested in (
        ("frozen_text_embeddings_pls_projection", "pls", pls_components),
        ("frozen_text_embeddings_cca_projection", "cca", cca_components),
    ):
        if mode not in methods:
            continue
        n_components = max(1, min(int(requested), rank_bound))
        if n_components != requested:
            warnings.append(
                f"{mode}: n_components reduced from {requested} to {n_components} "
                "to respect training-matrix rank bounds."
            )
        estimator = AlignmentEstimator(method=method, n_components=n_components, random_state=seed)
        with warnings_module.catch_warnings(record=True) as caught:
            warnings_module.simplefilter("always", ConvergenceWarning)
            estimator.fit(train_x, train_y)
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            warnings.append(
                f"{mode}: the iterative {method.upper()} solver hit its iteration limit; "
                "treat this mode's result as provisional."
            )
        scores[mode] = cosine_similarity(estimator.predict(test_x), test_y)
        metadata[mode] = {**estimator.state_metadata_, "n_components": n_components}

    if "frozen_text_embeddings_contrastive_projection" in methods:
        estimator = AlignmentEstimator(
            method="contrastive_projection",
            random_state=seed,
            epochs=contrastive_epochs,
            hidden_dim=contrastive_hidden_dim,
            learning_rate=contrastive_learning_rate,
            temperature=contrastive_temperature,
        )
        estimator.fit(train_x, train_y, group_ids=train_labels)
        scores["frozen_text_embeddings_contrastive_projection"] = cosine_similarity(
            estimator.predict(test_x), test_y
        )
        neural_state = estimator.state_metadata_.get("neural_state") or {}
        metadata["frozen_text_embeddings_contrastive_projection"] = {
            "method": "contrastive_projection",
            "positives": "training profiles sharing a treatment label",
            "epochs": contrastive_epochs,
            "hidden_dim": contrastive_hidden_dim,
            "learning_rate": contrastive_learning_rate,
            "temperature": contrastive_temperature,
            "final_loss": neural_state.get("final_loss"),
        }
    if "frozen_text_embeddings_gradient_boosting_projection" in methods:
        predictions, gbm_metadata = gradient_boosting_projection(
            train_x, train_y, test_x, random_state=seed, **(gbm_settings or {})
        )
        scores["frozen_text_embeddings_gradient_boosting_projection"] = cosine_similarity(
            predictions, test_y
        )
        metadata["frozen_text_embeddings_gradient_boosting_projection"] = gbm_metadata
    return scores, unavailable, metadata, warnings


def gradient_boosting_projection(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    *,
    components: int = 32,
    max_iter: int = 200,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 15,
    l2_regularization: float = 1.0,
    random_state: int = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reduced-rank gradient boosting from text embeddings to morphology.

    1. Principal components of training morphology: Y_c = U S V', keep r columns of V.
    2. One histogram gradient-boosted regressor per component score Y_c v_r.
    3. Predictions mapped back: Y_hat = T_hat V_r' + training mean.

    Early stopping is off: its random internal validation split would place
    replicate profiles of one treatment on both sides, which is the leakage the
    benchmark is designed to exclude.
    """

    train_x = np.asarray(train_x, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    y_mean = train_y.mean(axis=0)
    centered = train_y - y_mean
    _, singular_values, right_vectors = np.linalg.svd(centered, full_matrices=False)
    rank = int(min(components, right_vectors.shape[0], train_y.shape[1]))
    loadings = right_vectors[:rank].T  # m x r
    component_scores = centered @ loadings  # n x r
    predicted_scores = np.zeros((len(test_x), rank))
    iterations = []
    for column in range(rank):
        model = HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            early_stopping=False,
            random_state=random_state + column,
        )
        model.fit(train_x, component_scores[:, column])
        predicted_scores[:, column] = model.predict(test_x)
        iterations.append(int(model.n_iter_))
    variance = singular_values**2
    explained = float(variance[:rank].sum() / variance.sum()) if variance.sum() > 0 else 0.0
    return predicted_scores @ loadings.T + y_mean, {
        "method": "reduced_rank_histogram_gradient_boosting",
        "components": rank,
        "train_morphology_variance_explained": explained,
        "max_iter": max_iter,
        "iterations_per_component": sorted(set(iterations)),
        "learning_rate": learning_rate,
        "max_leaf_nodes": max_leaf_nodes,
        "l2_regularization": l2_regularization,
        "early_stopping": False,
    }


def vectorized_bootstrap_mean(
    values: np.ndarray,
    rng: np.random.Generator,
    bootstrap_samples: int,
    *,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> tuple[float, float, float]:
    """Percentile bootstrap of a mean, drawn in blocks.

    Same estimand as the frozen ``_bootstrap_mean`` (sample mean, 2.5th and
    97.5th percentiles of B resampled means) without a Python loop per draw.
    """

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return np.nan, np.nan, np.nan
    draws = max(int(bootstrap_samples), 1)
    means = np.empty(draws)
    for start in range(0, draws, chunk_size):
        stop = min(start + chunk_size, draws)
        index = rng.integers(0, len(finite), size=(stop - start, len(finite)))
        means[start:stop] = finite[index].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(finite.mean()), float(low), float(high)


def train_centroid_scores(
    train_y: np.ndarray,
    train_keys: np.ndarray,
    query_keys: np.ndarray,
    test_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cosine similarity between each query's training centroid and every test profile.

    The centroid for key g is the mean of preprocessed training morphology rows
    whose key equals g. Queries whose key has no training rows are flagged.
    """

    train_keys = np.asarray(train_keys, dtype=str)
    query_keys = np.asarray(query_keys, dtype=str)
    unique_keys, inverse = np.unique(train_keys, return_inverse=True)
    sums = np.zeros((len(unique_keys), train_y.shape[1]))
    np.add.at(sums, inverse, train_y)
    counts = np.bincount(inverse, minlength=len(unique_keys)).astype(float)
    centroids = sums / counts[:, None]
    position = {key: index for index, key in enumerate(unique_keys)}
    missing = np.array([key not in position for key in query_keys], dtype=bool)
    query_centroids = np.zeros((len(query_keys), train_y.shape[1]))
    for row, key in enumerate(query_keys):
        if key in position:
            query_centroids[row] = centroids[position[key]]
    scores = np.zeros((len(query_keys), test_y.shape[0]))
    if (~missing).any():
        scores[~missing] = cosine_similarity(query_centroids[~missing], test_y)
    return scores, missing


def _mask_unavailable_queries(frame: pd.DataFrame, missing: np.ndarray | None) -> pd.DataFrame:
    """Set metrics to NaN for queries a mode cannot score, instead of scoring ties."""

    frame = frame.copy()
    frame["mode_available"] = True
    if missing is None or not np.asarray(missing).any():
        return frame
    missing = np.asarray(missing, dtype=bool)
    frame.loc[missing, "mode_available"] = False
    metric_columns = [
        column
        for column in frame.columns
        if column == "average_precision" or column.startswith(("hit_at_", "recall_at_", "same_"))
    ]
    frame.loc[missing, metric_columns] = np.nan
    return frame
