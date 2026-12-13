# 从一把椅子读懂 PointCLIP 的两条分类路径

以 ModelNet40 测试物体 `chair/chair_0978.ply` 为例。输入只包含前 1,024 个点的 XYZ 坐标。零样本和少样本都把三维点云投影成二维深度图，两条路径使用的相机、CLIP 骨干和分类方式不同。

| 环节 | 零样本，表 1 的 ModelNet40 配置 | 少样本，ModelNet40 |
| --- | --- | --- |
| 深度图 | 6 张 121 × 121，再插值到 224 × 224 | 10 张 224 × 224 |
| 图像特征 | RN50，每个视角 1,024 维 | RN101，每个视角 512 维 |
| 椅子的文本提示 | `point cloud depth map of a chair.` | `point cloud of a big chair.` |
| 融合 | 按固定权重拼接 6 个单位向量 | 适配器学习跨视角信息，与原特征残差融合 |
| 物体表示 | 6,144 维 | 5,120 维 |
| 输出 | 40 个类别分数 | 40 个类别分数 |

对读使用[作者的固定提交](https://github.com/ZrrSkywalker/PointCLIP/tree/8656f2c0b275962da5efa6b56c691572e564b5b0)。按[复现指南](reproduction.md)准备后，作者源码位于 `reference/upstream/PointCLIP/`。在 VS Code 用 `Ctrl+P` 打开相应文件，按 `Ctrl+\` 并排比较。下文的 `B` 表示一批物体的数量。

## 1. 从物体 ID 到深度图

1. [scripts/modelnet40.py](../scripts/modelnet40.py) 的 `shard_index_files` 按文件清单遍历 HDF5 分片，用对应的 JSON 还原每行的物体 ID。[test_batches](../scripts/zeroshot/evaluate.py) 按顺序取点，得到 `[B, 1024, 3]`。两边首先核对物体 ID、真实标签和类别表。
2. [geometry/views.py](../src/pointclip_jittor/geometry/views.py) 的 `project_views` 和 `project_fewshot_views` 将点云变换到各相机坐标系。视角顺序决定后续特征的排列，也决定每个权重作用于哪个视角。
3. [geometry/rasterize.py](../src/pointclip_jittor/geometry/rasterize.py) 的 `project_camera_points` 执行透视除法、像素取整和越界过滤。落在同一像素的点以逆深度为权重求深度加权平均，空像素保留 0。`reindex_reduce` 分别计算加权深度和权重之和。
4. [projection_settings.py](../src/pointclip_jittor/projection_settings.py) 保存各数据集的分辨率、相机距离和固定视角权重。ModelNet10 与 ScanObjectNN 还启用 `eager_pixel_rounding`，用于对齐逐步浮点运算在半像素边界上的取整行为。

作者对应函数位于 [mv_utils_zs.py](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/trainers/mv_utils_zs.py) 和 [mv_utils_fs.py](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/trainers/mv_utils_fs.py)。先定位 `PCViews.get_img`，再看坐标变换和 `points2depth`。

![同一把椅子的六视角投影对照](../results/figures/chair_projection.png)

上图对应[作者仓库默认的 128 × 128 六视角检查](../results/chair/six_views.json)。表 1 的 ModelNet40 运行另用 121 × 121。少样本路径的[十视角检查](../results/chair/ten_views.json)还记录了图像特征和文本特征的余弦相似度。

## 2. 零样本分类

对照作者的 [PointCLIP_ZS.model_inference](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/trainers/zeroshot.py)，阅读 [ZeroShotPointCLIP](../src/pointclip_jittor/models/zeroshot.py)。

- **文本侧**在初始化时完成。[encoders/text.py](../src/pointclip_jittor/encoders/text.py) 使用上游 BPE 分词器，将 40 条类别提示送入 Jittor 文本 Transformer。每个文本向量复制六份，拼接后归一化，得到 `[40, 6144]`。
- **图像侧**在 `__call__` 中执行。单通道深度图插值后复制为三通道，[ModifiedResNet](../src/pointclip_jittor/encoders/visual.py) 编码并逐视角归一化，得到 `[B, 6, 1024]`。
- **类别得分**由视角特征乘上 `(3, 9, 5, 4, 5, 4)` 后展平，再与文本矩阵的转置相乘，并应用 CLIP 的分数缩放系数。对 `[B, 40]` 逐行取最大值索引即可得到预测类别。

以上宽度适用于 RN50。ModelNet10 的 RN101 补充对照使用 512 维向量，代码从编码器的 `output_dim` 获取宽度。ModelNet40 的 `repo` 配置采用等权，`table1` 配置采用论文固定权重。

## 3. 少样本前向与适配器

作者将 [PointCLIP_Model 与 Adapter](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/trainers/fewshot.py) 放在同一文件。本项目按下列职责拆分。

| 函数 | 输入与输出 | 实现要点 |
| --- | --- | --- |
| [FewShotPointCLIP.encode_views](../src/pointclip_jittor/models/fewshot.py) | XYZ → `[B, 10, 512]` 和深度图 | 冻结 RN101，保留原始视角特征供适配器使用 |
| [class_weights](../src/pointclip_jittor/models/fewshot.py) | `[40, 512]` → `[40, 5120]` | 按十视角重复并归一化文本 |
| [InterViewAdapter.execute](../src/pointclip_jittor/models/adapter.py) | `[B, 10, 512]` → `[B, 5120]` | 用十个可学习的 `fusion_ratio` 给特征加权。`global_f` 提取 512 维全局特征，`view_f` 将其映射回 5,120 维 |
| [score_views](../src/pointclip_jittor/models/fewshot.py) | 视角与文本特征 → `[B, 40]` | 归一化物体表示后计算类别分数。传入 `adapter=None` 可在相同特征上关闭适配器 |
| [smooth_loss](../src/pointclip_jittor/models/fewshot.py) | 类别分数、真实标签 → 标量损失 | 真类目标概率 0.8，其余每类为 0.2/39 |

`ViewBatchNorm` 暂时合并批次与视角维度，按 512 个通道计算归一化。适配器末尾固定用 **0.6 × 学习分支 + 0.4 × 原始拼接特征**。这两个残差系数与前面十个可学习的视角权重作用不同。

## 4. 从冻结特征到训练和评估

1. [extract_features.py](../scripts/fewshot/extract_features.py) 提取测试集和各轮增强训练集的图文特征。两框架的适配器训练共用 Jittor 生成的缓存，避免重复编码。
2. [protocol.py](../scripts/fewshot/protocol.py) 的 `support_rows` 在同一份[训练名单](../manifests/modelnet40_16shot_seed2.json)内按类选前 k 项。`ordered_epoch_caches` 检查样本、标签和文本顺序，按增强种子 1000 到 1249 排列。测试集始终独立。
3. [Jittor 训练](../scripts/fewshot/train.py)和 [PyTorch 训练](../scripts/pytorch/train_adapter.py)各自初始化参数。批大小 32，使用带动量的 SGD，第一轮预热，之后使用余弦学习率。16-shot 每轮有 640 个物体、20 次更新，250 轮共更新 5,000 次。
4. [evaluate.py](../scripts/fewshot/evaluate.py) 复用 `score_views`，比较关闭适配器、加载作者权重、加载自训权重三个条件。权重加载在 [load_adapter_npz](../src/pointclip_jittor/models/adapter.py)。[同一把椅子的排名](../results/chair/ranks_16shot.csv)可用于检查个例，整体结论以测试集结果为准。

作者 [RN101 配置](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/configs/trainers/PointCLIP_FS/rn101.yaml)设置了 `best_val`，[ModelNet40 加载器](https://github.com/ZrrSkywalker/PointCLIP/blob/8656f2c0b275962da5efa6b56c691572e564b5b0/datasets/modelnet40.py) 将测试数据也传给验证接口。这里统一报告末轮权重，避免用测试集选择轮次。

## 5. 实验入口与量化检查

| 实验 | 入口与记录 |
| --- | --- |
| ModelNet40 默认与表 1 配置 | [零样本评估](../scripts/zeroshot/evaluate.py) · [比较两次推理](../scripts/zeroshot/compare.py) |
| ModelNet10、ScanObjectNN | [准备输入](../scripts/datasets/prepare_table1.py) · [双框架入口](../scripts/zeroshot/table1.py) · [投影与预测检查](../tools/compare_table1.py) |
| ModelNet10 输入敏感性 | [OFF 采样](../scripts/datasets/prepare_modelnet10_controls.py) · [HDF5 匹配](../scripts/datasets/modelnet10_h5_control.py) · [冻结分数与权重搜索](../scripts/zeroshot/modelnet10_controls.py) |
| 少样本分类 | [十视角检查与完整训练](../scripts/fewshot/run.sh) · [分档训练](../scripts/fewshot/run_shot.sh) · [五档结果](../results/shot_comparison.csv) |
| 无 GPU 的统计核验 | [verify_results.py](../tools/verify_results.py) · [实验汇总](../README.md) |

从原始数据开始的命令、资源链接和目录要求见[复现指南](reproduction.md)。
