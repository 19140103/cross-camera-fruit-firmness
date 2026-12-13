# 光谱输入实验的复现方法

<a id="data"></a>
## 数据准备

使用 Python 3.11，在项目根目录安装依赖并获取上游相机波长表和测量元数据。

```bash
python -m pip install -r requirements.txt
git clone https://github.com/cogsys-tuebingen/deephs_fruit.git deephs_fruit
git -C deephs_fruit checkout 5f47812a3fb5bd8f0ed5367cedf9b464f83076c1
```

从 [DeepHS-Fruit v2](https://cogsys.cs.uni-tuebingen.de/webprojects/DeepHS-Fruit-2023-Datasets/) 获取光谱图像与 v2 标注，保留标注中记录的图像相对路径。

```text
deephs_fruit/core/spectral_io.py
DeepHS-Fruit/data/
├── annotations/
│   ├── train_only_labeled_v2.json
│   ├── val_v2.json
│   └── test_v2.json
├── Avocado/
├── Kaki/
├── Kiwi/
├── Mango/
└── Papaya/
```

数据已在其他位置时，可将环境变量 `DEEPHS_DATA` 指向包含 annotations 的 data 目录，将 `DEEPHS_CODE` 指向包含 core 的上游项目目录。

## 执行顺序

```bash
python -m physfruit.native_inputs
python -m physfruit.inter_native_transfer
python tools/check_input_settings.py --run runs/transfer
```

1. [输入构建](../physfruit/native_inputs.py)按果实、日期和侧面匹配两台相机的正面记录，保留硬度参考值大于零的样本。对每幅图像逐像元计算全波段平均强度，取第 45 至第 97 百分位区间内的像元，逐波段求均值。每个子集在 `runs/inputs/` 生成一份光谱 NPZ 和一份元数据 CSV。
2. [模型与选参](../physfruit/native_transfer.py)用标准化源光谱拟合 Elastic Net，正则化强度为 0.01，L1 混合比例为 0.5，最大迭代次数为 100000。训练标签为 ln(1 + 硬度)，预测后经逆变换还原。配对映射采用训练集两侧各自的标准化参数，按目标端到源端的方向拟合多输出岭回归。
3. [分组验证与汇总](../physfruit/inter_native_transfer.py)在每个子集内按物理果实分组。分组交叉验证重复 5 次，每次 5 折，划分种子为 20261002 加从 0 开始的重复编号。后期留出按贮藏天数排序，将最早的 60% 观测日向上取整后用于训练，其余观测日用于测试。
4. 每个外层训练集独立进行三折分组验证，种子为 20261208 + 100 × 重复编号 + 折编号，均从 0 起算。合并三折验证预测后，按原尺度硬度均方误差最小的原则选参。误差相同取候选顺序靠前者。

| 方法代码 | 论文名称 | 选参规则 |
| --- | --- | --- |
| `map_ridge_tuned` | 配对 Ridge 光谱映射 | 映射惩罚强度依次为 ∞、1000、300、100、30、10、1、0.1 |
| `map_ridge_fixed` | 固定参数对照 | 映射惩罚强度为 100 |
| `target_ridge` | 目标直接 Ridge | 回归惩罚强度与配对映射使用同一候选序列 |
| `target_pls` | 目标直接 PLS | 潜变量数依次为 1、2、3、5、8 |
| `target_pcr` | 目标直接 PCA+Ridge | 主成分数依次为 1、2、3、5、8，得分不白化，岭回归惩罚强度为 100 |

∞ 对应常数预测。配对映射输出源训练光谱均值，再由源模型预测。目标直接 Ridge 对训练集对数硬度均值作逆变换。

## 结果与图表

输入代码 `common20` 代表公共波长区间设置，`fullrange20` 代表全量程设置。字段 `source_rep` 和 `target_rep` 分别指定源端与目标端。分组验证每次重复先合并五折测试预测，再计算 R²、RMSE、MAE。均值和样本标准差在五次重复间计算。后期测试仅有一次日期划分，标准差列留空。RMSE 和 MAE 单位均为 g/cm²。

| 图表 | 数据与筛选条件 |
| --- | --- |
| 表1 | [samples.csv](../results/samples.csv) 中的 6 个子集及日期划分样本量 |
| 图2 | 分组验证 `grouped_cv`，配对 Ridge，两端均为公共波长区间或两端均为全量程 |
| 图3 | 分组验证，鳄梨 NIR→VIS 与 VIS→NIR，配对 Ridge 的四种输入组合 |
| 表2 | 分组验证，两端均为全量程，比较配对 Ridge 与三种目标直接模型 |
| 表3 | 后期留出 `storage_holdout`，配对 Ridge，两端同步改变输入。R² 差值绝对值不超过 10⁻¹⁰ 计为相同 |

复算结果写入 `runs/transfer/`。其中 `test_predictions.csv` 记录逐果预测，`selected_parameters.csv` 记录各折选参结果。核验程序将逐次评价和汇总指标与 [results](../results) 下的发布数据比较。以下命令可独立核验发布数据并生成两张结果图。

```bash
python tools/check_input_settings.py
python tools/plot_input_settings.py
```

[返回项目首页](../README.md)
