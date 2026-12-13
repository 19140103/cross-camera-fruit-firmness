"""Evaluate the four spectral input combinations with grouped and temporal splits."""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from physfruit.evaluation import repeated_group_folds
from physfruit.inter_domain_invariant import metric
from physfruit.native_inputs import SUBSETS
from physfruit.native_transfer import REPRESENTATIONS, evaluate


def blocks(meta):
    groups = meta.physical_uid.to_numpy()
    for repeat, splits in enumerate(repeated_group_folds(groups, seed=20261002)):
        yield 'grouped_cv', repeat, splits
    days = np.sort(meta.storage_days.unique())
    cutoff = days[int(np.ceil(len(days) * .6)) - 1]
    tr = np.flatnonzero(meta.storage_days.to_numpy() <= cutoff)
    te = np.flatnonzero(meta.storage_days.to_numpy() > cutoff)
    if not len(te) or set(groups[tr]) & set(groups[te]):
        raise ValueError("Expected disjoint early and late fruits")
    yield 'storage_holdout', 0, [(tr, te)]


def summarize(predictions, out):
    keys = ['fruit', 'direction', 'source_rep', 'target_rep', 'protocol', 'method']
    rows = []
    for key, part in predictions.groupby(keys + ['repeat']):
        if not part.physical_uid.is_unique:
            raise ValueError(f"Duplicate test fruit in {key}")
        values = metric(part.y_true, part.prediction)
        rows.append(dict(zip(keys + ['repeat'], key), **values, n_test=len(part)))
    repeats = pd.DataFrame(rows)
    repeats.to_csv(out / 'repeat_metrics.csv', index=False)
    summary = repeats.groupby(keys)[['R2', 'RMSE', 'MAE']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    summary.to_csv(out / 'summary.csv')


def run(inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("error", category=ConvergenceWarning)
    rows, parameters, counts = [], [], []
    for fruit, a, b in SUBSETS:
        name = f"{fruit}_{a}_{b}"
        meta = pd.read_csv(inputs / f"{name}.csv")
        groups = meta.physical_uid.to_numpy()
        y = meta.firmness_g_cm2.to_numpy(float)
        with np.load(inputs / f"{name}.npz") as cache:
            np.testing.assert_array_equal(cache['uids'], groups)
            arrays = {key: cache[key] for key in cache.files}
        for protocol, repeat, splits in blocks(meta):
            if protocol == 'storage_holdout':
                early, late = splits[0]
                counts.append(dict(fruit=fruit, camera_pair=f"{a}/{b}", n=len(y),
                                   series=meta.series.iloc[0], early=len(early), late=len(late)))
            for fold, (tr, te) in enumerate(splits):
                seed = 20261208 + 100 * repeat + fold
                for s, t in [(a, b), (b, a)]:
                    for sr, target in REPRESENTATIONS:
                        src = arrays[f"{s}_{sr}"]
                        tgt = arrays[f"{t}_{target}"]
                        context = dict(fruit=fruit, direction=f"{s}->{t}", protocol=protocol,
                                       repeat=repeat, outer_fold=fold, source_rep=sr, target_rep=target)
                        pred, selected = evaluate(
                            src[tr], tgt[tr], y[tr], groups[tr], tgt[te], seed)
                        parameters.extend(dict(context, **item) for item in selected)
                        for method, values in pred.items():
                            for i, value in zip(te, values):
                                rows.append(dict(context, method=method, physical_uid=groups[i],
                                                 y_true=y[i], prediction=value))
        print(f"{name}: both directions complete", flush=True)
    pd.DataFrame(counts).to_csv(out / "samples.csv", index=False)
    pd.DataFrame(parameters).to_csv(out / "selected_parameters.csv", index=False)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    summarize(predictions, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=Path('runs/inputs'))
    parser.add_argument('--output', type=Path, default=Path('runs/transfer'))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.inputs, args.output)
