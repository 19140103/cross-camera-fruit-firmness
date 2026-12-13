"""Build both 20-channel inputs from the same paired DeepHS-Fruit v2 observations."""
import argparse
from pathlib import Path

import numpy as np

from physfruit.envi import read_cube
from physfruit.labels import CUBE_ROOT, camera_pairs, load_records

SUBSETS = [('Avocado', 'VIS', 'NIR'), ('Avocado', 'VIS', 'VIS_COR'),
           ('Kaki', 'VIS', 'VIS_COR'), ('Kiwi', 'VIS', 'NIR'),
           ('Mango', 'VIS', 'VIS_COR'), ('Papaya', 'VIS', 'VIS_COR')]


def mean_spectrum(cube):
    intensity = cube.mean(axis=2)
    lo, hi = np.percentile(intensity, [45, 97])
    return cube[(intensity >= lo) & (intensity <= hi)].mean(axis=0)


def paired_records(records, fruit, a, b):
    data = records[records.fruit == fruit]
    pairs = camera_pairs(data, a, b)
    labels = data[data.firmness_g_cm2 > 0].drop_duplicates("uid")
    columns = ["uid", "physical_uid", "firmness_g_cm2", "series", "day", "storage_days"]
    meta = pairs[pairs.side == "front"].merge(labels[columns], on="uid")
    meta = meta.sort_values("uid").reset_index(drop=True)
    if not meta.physical_uid.is_unique or meta.storage_days.isna().any():
        raise ValueError(f"Check paired observations for {fruit} {a}/{b}")
    return meta


def inputs(spectra, wavelengths, grid):
    indices = np.linspace(0, spectra.shape[1]-1, 20).round().astype(int)
    if len(np.unique(indices)) != 20 or spectra.shape[1] != len(wavelengths):
        raise ValueError("Channel count does not match the wavelength table")
    common = np.stack([np.interp(grid, wavelengths, row) for row in spectra])
    return common, spectra[:, indices].astype(np.float64), indices


def prepare(out):
    from core.spectral_io import VIS_BANDS, VIS_COR_BANDS, NIR_BANDS

    waves = {"VIS": VIS_BANDS, "VIS_COR": VIS_COR_BANDS, "NIR": NIR_BANDS}
    records = load_records().df
    out.mkdir(parents=True, exist_ok=True)
    for fruit, a, b in SUBSETS:
        name = f"{fruit}_{a}_{b}"
        meta = paired_records(records, fruit, a, b)
        grid = np.linspace(max(min(waves[a]), min(waves[b])) + 5,
                           min(max(waves[a]), max(waves[b])) - 5, 20)
        arrays = {"grid": grid, "uids": meta.physical_uid.to_numpy(dtype=str)}
        for camera in [a, b]:
            spectra = []
            for file in meta["data_file_" + camera]:
                path = Path(CUBE_ROOT) / file
                cube, _ = read_cube(str(path.with_suffix("")))
                spectra.append(mean_spectrum(cube))
            common, native, indices = inputs(np.stack(spectra), waves[camera], grid)
            arrays[camera + "_common20"] = common
            arrays[camera + "_fullrange20"] = native
            arrays[camera + "_indices"] = indices
        np.savez_compressed(out / f"{name}.npz", **arrays)
        meta.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(meta)} paired fruits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/inputs"))
    prepare(parser.parse_args().output)
