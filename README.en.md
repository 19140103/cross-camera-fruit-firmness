# Effects of spectral input settings on cross-camera transfer of fruit firmness models

[中文](README.md) · [Release v1.0.0](https://github.com/19140103/cross-camera-fruit-firmness/releases/tag/v1.0.0) · [Results](results/summary.csv)

This repository compares two ways to construct **20 input channels per camera** for predicting fruit firmness across hyperspectral cameras. The common-range setting interpolates both spectra onto 20 equally spaced wavelengths within their overlap, inset 5 nm at each end. The full-range setting selects 20 native channels at uniform index intervals across each camera’s range.

The study covers five fruit types, six camera-paired subsets and twelve transfer directions in DeepHS-Fruit v2. Directions denote source → target. Training pairs support a Ridge mapping from target spectra to source coordinates. The source Elastic Net model then predicts firmness. Only target spectra are required at prediction time.

## Findings

In five repeats of five-fold cross-validation grouped by physical fruit, full-range inputs yielded higher mean R² in 10 of 12 directions. For avocado NIR→VIS, mean R² increased from −0.076 to 0.610 and RMSE fell from 6286.8 to 3771.2 g/cm². Points and bars show means and sample standard deviations across repeats.

![Figure 2. Common-range and full-range inputs](docs/figures/input_settings_fig2.png)

For avocado NIR→VIS, changing the target VIS input and refitting the mapping while retaining the source model gave a mean R² of 0.564. For VIS→NIR, changing the source VIS input and retraining the source model gave 0.343, close to 0.348 when changing both inputs.

![Figure 3. One-sided input changes for avocado](docs/figures/input_settings_fig3.png)

With full-range inputs, paired mapping exceeded direct target Ridge, PLS and PCA+Ridge in mean R² in 8, 10 and 6 directions, respectively. In the later-storage holdout, full-range R² was higher in four directions, tied in two and lower in six. Only kiwifruit VIS→NIR had a positive full-range R² (0.356).

## Verify and plot

Use Python 3.11 and run from the repository root. The plots use Chinese labels and require a font such as SimSun or Noto Serif CJK SC.

```bash
python -m pip install -r requirements.txt
python tools/check_input_settings.py
python tools/plot_input_settings.py
```

The verifier checks [1,440 evaluations](results/repeat_metrics.csv), [480 summaries](results/summary.csv) and [32 plotted values](results/figure_data.csv). The plotting script writes PDF, SVG and 600 dpi PNG files to `outputs/input_settings/`.

## Reproduce from raw images

Place the [DeepHS-Fruit v2](https://cogsys.cs.uni-tuebingen.de/webprojects/DeepHS-Fruit-2023-Datasets/) images and annotations under `DeepHS-Fruit/data/` using the [directory layout](docs/input_settings.md#data). Run the following commands from the repository root.

```bash
git clone https://github.com/cogsys-tuebingen/deephs_fruit.git deephs_fruit
git -C deephs_fruit checkout 5f47812a3fb5bd8f0ed5367cedf9b464f83076c1
python -m physfruit.native_inputs
python -m physfruit.inter_native_transfer
python tools/check_input_settings.py --run runs/transfer
python -m pytest -q
```

The first module builds paired spectra in `runs/inputs/`. The second exports held-out predictions, selected parameters, sample counts and metrics to `runs/transfer/`. See [sample counts](results/samples.csv), the [dataset paper](https://doi.org/10.1109/IJCNN52387.2021.9533728) and the [earlier calibration benchmarks](https://github.com/19140103/cross-camera-fruit-firmness/tree/figures-2026-11-24).
