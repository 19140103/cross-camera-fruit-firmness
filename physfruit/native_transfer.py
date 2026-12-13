"""Existing linear transfer baselines for unequal camera wavelength spaces."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline

from physfruit.evaluation import grouped_folds

ALPHAS = (np.inf, 1000., 300., 100., 30., 10., 1., .1)
COMPONENTS = (1, 2, 3, 5, 8)
REPRESENTATIONS = (
    ('common20', 'common20'), ('fullrange20', 'fullrange20'),
    ('common20', 'fullrange20'), ('fullrange20', 'common20'))
PARAMETERS = {
    'map_ridge_tuned': [('alpha', a) for a in ALPHAS],
    'target_ridge': [('alpha', a) for a in ALPHAS],
    'target_pcr': [('components', r) for r in COMPONENTS],
    'target_pls': [('components', r) for r in COMPONENTS],
}


def source_model():
    return make_pipeline(StandardScaler(), ElasticNet(
        alpha=0.01, l1_ratio=0.5, max_iter=100000))


def ridge_bank(train, y, query):
    scaler = StandardScaler().fit(train)
    x, q = scaler.transform(train), scaler.transform(query)
    log_y = np.log1p(y)
    return np.column_stack([np.full(len(query), np.expm1(log_y.mean())) if np.isinf(alpha)
        else np.expm1(Ridge(alpha=alpha).fit(x, log_y).predict(q)) for alpha in ALPHAS])


def prediction_bank(src, tgt, y, query):
    """All fitting uses training data; accepts no source test spectra/test labels."""
    src, tgt, y, query = [np.asarray(v, dtype=np.float64) for v in (src, tgt, y, query)]
    log_y = np.log1p(y)
    reg = source_model().fit(src, log_y)
    ms, ss = src.mean(0), src.std(0) + 1e-6
    mt, st = tgt.mean(0), tgt.std(0) + 1e-6
    x, q, z = (tgt-mt)/st, (query-mt)/st, (src-ms)/ss
    # Preserve the fitted intercept when centering finite-precision arrays.
    xc, zc = x.mean(0), z.mean(0)
    x, q, z = x-xc, q-xc, z-zc
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    uz = u.T @ z
    teacher = reg.predict(src)
    teacher_mean = teacher.mean()
    teacher_u = u.T @ (teacher-teacher_mean)
    label_u = u.T @ (log_y-log_y.mean())
    banks = {name: [] for name in PARAMETERS}
    diagnostics = []
    for alpha in ALPHAS:
        weights = np.zeros_like(singular) if np.isinf(alpha) else singular/(singular**2+alpha)
        design = (q @ vt.T) * weights
        mapped = (design @ uz + zc)*ss+ms
        matrix_log = reg.predict(mapped)
        scalar_log = teacher_mean + design @ teacher_u
        error = float(np.max(np.abs(matrix_log-scalar_log)))
        np.testing.assert_allclose(matrix_log, scalar_log, rtol=1e-9, atol=1e-9)
        diagnostics.append(dict(method='map_ridge_tuned', parameter=alpha, max_log_difference=error,
                                effective_df=float(np.sum(singular*weights))))
        banks['map_ridge_tuned'].append(np.expm1(matrix_log))
    for count in COMPONENTS:
        assert count <= min(len(y)-1, tgt.shape[1])
        weights = singular[:count]/(singular[:count]**2+100.)
        design = (q @ vt[:count].T)*weights
        banks['target_pcr'].append(np.expm1(log_y.mean()+design @ label_u[:count]))
    target_scale = StandardScaler().fit(tgt)
    tx, tq = target_scale.transform(tgt), target_scale.transform(query)
    for count in COMPONENTS:
        pls = PLSRegression(n_components=count, scale=False, max_iter=2000, tol=1e-8)
        banks['target_pls'].append(np.expm1(pls.fit(tx, log_y).predict(tq).reshape(-1)))
    banks['target_ridge'] = ridge_bank(tgt, y, query)
    banks = {name: np.column_stack(values) if isinstance(values, list) else values
             for name, values in banks.items()}
    fixed = dict(map_ridge_fixed=banks['map_ridge_tuned'][:, ALPHAS.index(100.)])
    for values in list(banks.values())+list(fixed.values()):
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite prediction; candidate outputs must not be silently removed')
    return fixed, banks, reg, diagnostics


def crossfit(src, tgt, y, groups, seed):
    splits = grouped_folds(groups, folds=3, seed=seed)
    oof = {name: np.empty((len(y), len(options))) for name, options in PARAMETERS.items()}
    diagnostics = []
    for fold, (tr, va) in enumerate(splits):
        _, banks, _, checks = prediction_bank(src[tr], tgt[tr], y[tr], tgt[va])
        for name, values in banks.items():
            oof[name][va] = values
        diagnostics.extend(dict(row, stage='inner', inner_fold=fold) for row in checks)
    return oof, splits, diagnostics


def evaluate(src, tgt, y, groups, query, seed):
    oof, _, _ = crossfit(src, tgt, y, groups, seed)
    predictions, banks, _, _ = prediction_bank(src, tgt, y, query)
    selected = []
    for name, options in PARAMETERS.items():
        losses = np.mean((oof[name]-y[:, None])**2, axis=0)
        best = int(np.argmin(losses))
        predictions[name] = banks[name][:, best]
        parameter, value = options[best]
        selected.append(dict(method=name, candidate=best, parameter=parameter,
                             value=value, inner_mse=float(losses[best])))
    return predictions, selected
