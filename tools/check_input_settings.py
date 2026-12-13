"""Rebuild paper metrics from repeat-level results or a fresh run."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
KEY = ["fruit", "direction", "source_rep", "target_rep", "protocol", "method"]


def check(folder):
    repeats = pd.read_csv(folder / "repeat_metrics.csv")
    expected = pd.read_csv(RESULTS / "repeat_metrics.csv")
    index = KEY + ["repeat"]
    pd.testing.assert_frame_equal(repeats.set_index(index).sort_index(),
                                  expected.set_index(index).sort_index(),
                                  rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(pd.read_csv(folder / "samples.csv"),
                                  pd.read_csv(RESULTS / "samples.csv"))
    agg = repeats.groupby(KEY)[["R2", "RMSE", "MAE"]].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    for file in {folder / "summary.csv", RESULTS / "summary.csv"}:
        reference = pd.read_csv(file).set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(agg, reference, rtol=1e-9, atol=1e-9)
    plotted = pd.read_csv(RESULTS / "figure_data.csv")
    for row in plotted.itertuples():
        key = (row.fruit, row.direction, row.source_rep, row.target_rep,
               "grouped_cv", "map_ridge_tuned")
        np.testing.assert_allclose(agg.loc[key, ["R2_mean", "R2_std"]],
                                   [row.R2_mean, row.R2_std], atol=1e-10, rtol=1e-9)
    assert len(plotted) == 32
    wide = agg.R2_mean.unstack(["source_rep", "target_rep", "method"])
    full = wide["fullrange20", "fullrange20", "map_ridge_tuned"]
    common = wide["common20", "common20", "map_ridge_tuned"]
    delta = full - common
    grouped = delta.xs("grouped_cv", level="protocol")
    late = delta.xs("storage_holdout", level="protocol")
    assert len(grouped) == len(late) == 12
    assert (grouped > 0).sum() == 10 and grouped.idxmax() == ("Avocado", "NIR->VIS")
    assert ((late > 1e-10).sum(), (late.abs() <= 1e-10).sum(), (late < -1e-10).sum()) == (4, 2, 6)
    r2 = full.xs("storage_holdout", level="protocol")
    assert list(r2[r2 > 0].index) == [("Kiwi", "VIS->NIR")]
    wins = []
    for method in ["target_ridge", "target_pls", "target_pcr"]:
        gap = full - wide["fullrange20", "fullrange20", method]
        wins.append(int((gap.xs("grouped_cv", level="protocol") > 0).sum()))
    assert wins == [8, 10, 6]
    print(f"Verified {len(repeats)} evaluations, {len(agg)} summaries and {len(plotted)} plotted values.")
    print("Full range vs common range: 10/12 higher in grouped CV, 4 higher / 2 tied / 6 lower in late storage.")
    print("Paired mapping vs direct Ridge / PLS / PCA+Ridge:", *wins)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULTS)
    check(parser.parse_args().run)
