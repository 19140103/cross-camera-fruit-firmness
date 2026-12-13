"""Scientific implementation checks for unequal-space transfer baselines."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from physfruit.inter_domain_invariant import fit_pair_ridge
from physfruit.native_transfer import ALPHAS, crossfit, prediction_bank


def example():
    rng = np.random.default_rng(312)
    latent = rng.normal(size=(30, 4))
    src = latent @ rng.normal(size=(4, 13)) + .1*rng.normal(size=(30, 13))
    tgt = latent @ rng.normal(size=(4, 17)) + .1*rng.normal(size=(30, 17))
    y = np.exp(3+.3*latent[:, 0])
    return src, tgt, y


def test_ridge_mapping_matches_existing_rectangular_implementation():
    src, tgt, y = example()
    fixed, banks, reg, _ = prediction_bank(src[:24], tgt[:24], y[:24], tgt[24:])
    for j, alpha in enumerate(ALPHAS):
        if np.isfinite(alpha):
            expected = np.expm1(reg.predict(fit_pair_ridge(src[:24], tgt[:24], tgt[24:], alpha)))
            np.testing.assert_allclose(banks['map_ridge_tuned'][:, j], expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(fixed['map_ridge_fixed'], banks['map_ridge_tuned'][:, 3])


def test_pcr_matches_independent_sklearn_pipeline_and_scalar_equivalence():
    src, tgt, y = example()
    _, banks, reg, checks = prediction_bank(src[:24], tgt[:24], y[:24], tgt[24:])
    mean, sd = tgt[:24].mean(0), tgt[:24].std(0)+1e-6
    pca = PCA(n_components=3, svd_solver='full').fit((tgt[:24]-mean)/sd)
    train, query = pca.transform((tgt[:24]-mean)/sd), pca.transform((tgt[24:]-mean)/sd)
    label = np.log1p(y[:24])
    expected = np.expm1(Ridge(alpha=100).fit(train, label).predict(query))
    np.testing.assert_allclose(banks['target_pcr'][:, 2], expected, rtol=1e-10, atol=1e-10)
    assert max(v['max_log_difference'] for v in checks) < 1e-10


def test_oof_validation_labels_and_source_spectra_cannot_leak():
    src, tgt, y = example()
    groups = np.array([f'fruit{i}' for i in range(len(y))])
    first, splits, _ = crossfit(src, tgt, y, groups, 50)
    _, va = splits[0]
    changed_y, changed_src = y.copy(), src.copy()
    changed_y[va] *= 20
    changed_src[va] += 100
    second, _, _ = crossfit(changed_src, tgt, changed_y, groups, 50)
    for name in first:
        np.testing.assert_allclose(first[name][va], second[name][va], rtol=0, atol=0)


def test_column_permutation_is_not_assumed_to_match_wavelengths():
    src, tgt, y = example()
    first, banks1, _, _ = prediction_bank(src[:24], tgt[:24], y[:24], tgt[24:])
    second, banks2, _, _ = prediction_bank(src[:24], tgt[:24, ::-1], y[:24], tgt[24:, ::-1])
    for name in banks1:
        np.testing.assert_allclose(banks1[name], banks2[name], rtol=1e-6, atol=1e-6)


def test_float32_cache_is_promoted_before_fitting():
    src, tgt, y = [v.astype(np.float32) for v in example()]
    _, first, _, checks = prediction_bank(src[:24], tgt[:24], y[:24], tgt[24:])
    _, second, _, _ = prediction_bank(src[:24].astype(float), tgt[:24].astype(float),
                                      y[:24].astype(float), tgt[24:].astype(float))
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert max(v['max_log_difference'] for v in checks) < 1e-10
