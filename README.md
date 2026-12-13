# 光谱输入设置对跨相机果实硬度模型传递的影响

**Effects of spectral input settings on cross-camera transfer of fruit firmness models**

[English](README.en.md) · [下载 v1.0.0](https://github.com/19140103/cross-camera-fruit-firmness/releases/tag/v1.0.0) · [实验方法与数据说明](docs/input_settings.md) · [结果汇总](results/summary.csv)

更换高光谱相机后，果实硬度预测模型能否继续使用？本项目在每台相机均使用 **20 个输入通道** 的条件下，比较两种光谱输入方式，并分别调整源相机和目标相机的输入，考察保留源模型与重新训练源模型时的预测表现。

| 光谱输入 | 20 个通道的构建方式 |
| --- | --- |
| 公共波长区间 | 将两台相机的光谱重叠区间两端各内缩 5 nm，等间距选取 20 个波长点，线性插值至统一网格 |
| 全量程 | 在每台相机的完整原生通道序列中，按序号从首至末均匀选取 20 个通道 |

## 主要结果

实验采用 DeepHS-Fruit v2 数据集，覆盖 5 类水果、6 个相机配对子集和 12 个传递方向。方向按源相机 → 目标相机表示。训练时使用配对光谱拟合从目标相机到源相机的岭回归映射，测试时仅输入目标相机光谱。

**分组交叉验证**中，全量程设置在 12 个方向中的 10 个方向取得了更高的平均 R²。鳄梨 NIR→VIS 的平均 R² 由 −0.076 提高至 0.610，RMSE 由 6286.8 降至 3771.2 g/cm²。图中的点和误差线分别表示 5 次重复的均值和样本标准差。

![图2 公共波长区间与全量程输入的交叉验证结果](docs/figures/input_settings_fig2.png)

**鳄梨 VIS/NIR 单侧对照**显示，调整 VIS 输入带来的改善较大。在 NIR→VIS 方向，保留 NIR 源模型并重新拟合映射后，平均 R² 达到 0.564。在 VIS→NIR 方向，仅改变 VIS 输入并重新训练源模型后，平均 R² 为 0.343，与两端同时调整时的 0.348 接近。

![图3 鳄梨两个传递方向的单侧输入对照](docs/figures/input_settings_fig3.png)

| 对照实验 | 结果 |
| --- | --- |
| 目标相机直接建模 | 两端均采用全量程输入时，配对映射的平均 R² 分别在 8、10、6 个方向上高于直接 Ridge、PLS、PCA+Ridge |
| 贮藏后期留出测试 | 与公共波长区间设置相比，全量程设置的 R² 在 4 个方向上升、2 个持平、6 个下降。全量程设置下仅猕猴桃 VIS→NIR 的 R² 为正（0.356） |

## 核验结果与绘图

使用 Python 3.11，在项目根目录执行以下命令。核验和绘图只需仓库中的汇总数据。

```bash
python -m pip install -r requirements.txt
python tools/check_input_settings.py
python tools/plot_input_settings.py
```

结果核验覆盖 1,440 条评价记录、480 组汇总指标和 32 个绘图数据点。绘图脚本在 `outputs/input_settings/` 生成 PDF、SVG 和 600 dpi PNG。中文字体可使用宋体或思源宋体。

## 从原始图像复现实验

按[数据准备说明](docs/input_settings.md#data)放置 DeepHS-Fruit v2 图像、标注及相机波长表，然后依次执行以下命令。

```bash
python -m physfruit.native_inputs
python -m physfruit.inter_native_transfer
python tools/check_input_settings.py --run runs/transfer
python -m pytest -q
```

| 文件 | 内容 |
| --- | --- |
| [样本统计](results/samples.csv) | 各配对子集的采集系列、总样本数及早期训练和后期测试数量 |
| [逐次评价](results/repeat_metrics.csv) | 分组交叉验证各次重复和单次后期留出的指标 |
| [汇总指标](results/summary.csv) | 按水果、传递方向、两端输入、验证方式和方法汇总的 R²、RMSE、MAE |
| [绘图数据](results/figure_data.csv) | 图 2 与图 3 中每个点的平均 R² 和样本标准差 |

## 数据来源

[DeepHS-Fruit v2 数据集](https://cogsys.cs.uni-tuebingen.de/webprojects/DeepHS-Fruit-2023-Datasets/) · [数据集官方项目](https://github.com/cogsys-tuebingen/deephs_fruit) · [数据集论文](https://doi.org/10.1109/IJCNN52387.2021.9533728)

[早期校准方法对照实验归档](https://github.com/19140103/cross-camera-fruit-firmness/tree/figures-2026-11-24)
