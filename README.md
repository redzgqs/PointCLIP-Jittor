# PointCLIP-Jittor

[PointCLIP: Point Cloud Understanding by CLIP](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_PointCLIP_Point_Cloud_Understanding_by_CLIP_CVPR_2022_paper.html)（CVPR 2022）的 Jittor 复现，附 PyTorch 对照实验。模型将每个物体的 1,024 个 XYZ 点投影成多视角深度图，用冻结的 CLIP 编码图像和类别文本，再通过相似度完成分类。少样本实验仅训练跨视角适配器。

复现范围包括 ModelNet10、ModelNet40 和 ScanObjectNN 的零样本分类，以及 ModelNet40 上每类 1、2、4、8、16 个训练样本的少样本分类。**ModelNet40 16-shot 自训 Top‑1 为 Jittor 85.33%、PyTorch 85.05%**，两者使用相同的冻结特征。

[环境与重跑命令](docs/reproduction.md) · [源码对读](docs/code-walkthrough.md) · [实验数据](results/) · [作者实现](https://github.com/ZrrSkywalker/PointCLIP/tree/8656f2c0b275962da5efa6b56c691572e564b5b0) · [OpenAI CLIP](https://github.com/openai/CLIP)

## 快速核验

首次使用可执行以下三行。已有本地副本时，在仓库根目录运行最后一行即可。核验只需 Python 3.8 或更高版本的标准库，无需下载数据集或安装训练框架。

```bash
git clone https://github.com/redzgqs/PointCLIP-Jittor.git
cd PointCLIP-Jittor
python tools/verify_results.py
```

脚本从 **6,839 条零样本排名**和 **12,340 条少样本排名**复算 Top‑1、Top‑5 与两个框架预测相同的次数，检查 ModelNet40 测试集是否一致，并核对 16-shot 的逐轮损失和 ModelNet10 对照汇总。要从点云重新推理或训练，请按[复现指南](docs/reproduction.md)准备两个 Python 环境、数据和预训练权重。

## 代码结构

| 路径 | 职责 |
| --- | --- |
| [src/pointclip_jittor/geometry](src/pointclip_jittor/geometry/) | 相机旋转、透视投影和同一像素上的深度聚合 |
| [src/pointclip_jittor/encoders](src/pointclip_jittor/encoders/) | CLIP 图像编码器、文本编码器与权重加载 |
| [src/pointclip_jittor/models](src/pointclip_jittor/models/) | [零样本前向](src/pointclip_jittor/models/zeroshot.py)、[少样本前向与损失](src/pointclip_jittor/models/fewshot.py)、[跨视角适配器](src/pointclip_jittor/models/adapter.py) |
| [scripts/setup](scripts/setup/) · [scripts/datasets](scripts/datasets/) | 转换预训练权重，准备固定测试输入及 ModelNet10 对照组 |
| [scripts/zeroshot](scripts/zeroshot/) · [scripts/fewshot](scripts/fewshot/) | 推理、特征提取、适配器训练与评估 |
| [scripts/pytorch](scripts/pytorch/) · [scripts/projection](scripts/projection/) · [tools](tools/) | 调用作者 PyTorch 代码，核对投影、预测与统计结果 |
| [manifests](manifests/) · [results](results/) | 固定训练样本名单、排名、指标与图表 |

数据、权重、作者仓库、特征缓存和新运行的输出分别放在 `data/`、`weights/`、`reference/`、`.cache/` 和 `runs/`。这些目录只在本地使用。`results/` 保存本次报告引用的结果。

## 零样本分类

两个框架从相同的 XYZ 独立推理，采用 RN50、六视角及[按数据集固定的投影参数和视角权重](src/pointclip_jittor/projection_settings.py)。最后一列统计首选类别相同的记录数，两边都预测错误也可能一致。

| 测试划分 | 论文参考 | Jittor Top‑1 | PyTorch Top‑1 | 首选相同 / 总数 |
| --- | ---: | ---: | ---: | ---: |
| ModelNet10 | 30.23% | 21.81% | 21.70% | 886 / 908 |
| ModelNet40 | 20.18% | 19.29% | 19.17% | 2,419 / 2,468 |
| ScanObjectNN PB_T50_RS | 15.38% | 14.47% | 14.47% | 2,856 / 2,882 |
| ScanObjectNN OBJ_BG（补充） | 19.28% | 16.87% | 16.70% | 576 / 581 |

前三个参考值取自 [PointCLIP 表 1](https://arxiv.org/pdf/2112.02413#page=6)。[PointCLIP V2 表 2](https://arxiv.org/pdf/2211.11682#page=6) 将 15.38% 列在 PB_T50_RS 下，并给出 OBJ_BG 的 19.28%。后作在 ScanObjectNN 上列出的骨干为 ViT‑B/16，本次统一使用 RN50，比较时需保留这一差异。

ModelNet40 另测了作者仓库默认的 128 × 128 六视角等权配置，Jittor 和 PyTorch 分别为 19.41% 和 19.45%。上表采用 121 × 121 和固定权重。对 ModelNet10 与两个 ScanObjectNN 划分另做了逐像素核验，26,226 张深度图的前景掩码全部一致，最大深度绝对差小于 8.35 × 10⁻⁷。

[零样本汇总](results/zero_table1.csv) · [逐样本前五名](results/zero_predictions.csv) · [投影核验](results/zero_projection.csv) · [同一把椅子的六视角投影](results/figures/chair_projection.png)

### ModelNet10 的输入对照

ModelNet10 与论文的差距最大。首次实验从 Princeton OFF 网格重新采点，Jittor 答对 198 个物体，PyTorch 答对 197 个。后续在相同 908 个物体上复跑时，原输入下两个框架均答对 198 个，首选类别相同的有 880 个。上表保留首次结果，以下为后续对照，均使用 RN50 和论文固定权重。

| 点云来源与预处理 | Jittor Top‑1 | PyTorch Top‑1 |
| --- | ---: | ---: |
| OFF 表面采样，轴变换后归一化 | 21.81% | 21.81% |
| 对应 HDF5 记录的前 1,024 点，重新归一化 | 26.65% | 26.32% |
| 同一批 HDF5 点，保留存储坐标 | 26.87% | 27.42% |

点云来源和预处理会影响结果。现有对照无法确定作者当年使用的逐点输入，也无法单独解释与论文的全部差距。使用训练标签校准权重的结果另列。使用测试标签搜索权重的行标记为 `test_labels_used_to_choose_weights=True`，仅用于诊断，不计入零样本成绩。

[双框架复跑](results/modelnet10_frameworks.csv) · [采点、坐标、骨干和权重对照](results/modelnet10_controls.csv) · [作者关于数据的说明](https://github.com/ZrrSkywalker/PointCLIP/issues/5#issuecomment-1088865961)

![ModelNet10 固定视角权重下不同点云输入与骨干的准确率](results/figures/modelnet10_controls.png)

## ModelNet40 少样本分类

从训练集按种子 2 固定[每类 16 个物体的名单](manifests/modelnet40_16shot_seed2.json)，各档取每类前 k 个，统一评估 2,468 个测试物体。两个框架读取相同的十视角 RN101 冻结特征，使用相同的逐轮增强样本、批次顺序和学习率，分别初始化并训练适配器。下表使用第 250 轮权重，报告单个种子的结果。

| 每类样本 | 训练物体 | Jittor Top‑1 | PyTorch Top‑1 | Jittor Top‑5 | PyTorch Top‑5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40 | 49.31% | 49.23% | 81.08% | 79.98% |
| 2 | 80 | 63.57% | 63.94% | 86.71% | 86.95% |
| 4 | 160 | 74.27% | 74.80% | 93.52% | 93.60% |
| 8 | 320 | 81.36% | 81.24% | 95.58% | 95.34% |
| 16 | 640 | **85.33%** | **85.05%** | 97.04% | 97.00% |

![ModelNet40 每类样本数与分类准确率的关系](results/figures/shot_comparison.png)

**适配器对照。** 在同一份 RN101 十视角特征上，关闭适配器时两边均为 9.60%，加载作者 16-shot 权重后均为 86.59%。独立训练后两边分别答对 2,106 和 2,099 个物体，论文的 16-shot 参考值为 87.20%。关闭适配器仍沿用少样本的相机、骨干和文本模板，不能与前面的 RN50 零样本结果直接比较。

[五档统计](results/shot_comparison.csv) · [逐样本前五名](results/predictions.csv) · [16-shot 逐轮损失](results/loss_16shot.csv) · [损失曲线](results/figures/loss_16shot.png) · [含独立编码与共享特征的全部 ModelNet40 对照](results/all_protocols.csv)

## 参考工作

- Zhang 等，[PointCLIP: Point Cloud Understanding by CLIP](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_PointCLIP_Point_Cloud_Understanding_by_CLIP_CVPR_2022_paper.html)，CVPR 2022。[原始代码](https://github.com/ZrrSkywalker/PointCLIP)
- Radford 等，[Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，ICML 2021。[CLIP 权重与代码](https://github.com/openai/CLIP)
- Zhu 等，[PointCLIP V2](https://arxiv.org/abs/2211.11682)，ICCV 2023。本文引用其中的划分与配置说明。
