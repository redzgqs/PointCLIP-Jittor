# 从公开数据重跑 PointCLIP

从本仓库根目录打开 Linux Bash。第一次运行可以先复核发布结果，再用一把椅子检查投影，最后按需运行全量分类。下表列出各实验需要下载的资源。

| 目标 | 数据、权重与设备 | 完成标志 |
| --- | --- | --- |
| 核对已发布的分类结果 | Python 3 标准库即可 | `python3 tools/verify_results.py` 从逐物体排名复核四个零样本划分、五档少样本的指标，并检查 16-shot 损失和 ModelNet10 对照汇总 |
| 检查六视角投影 | 作者代码、ModelNet40 HDF5、两个框架和一张支持 CUDA 的 GPU | 同一把椅子的六张图前景像素一致 |
| 重跑论文表 1 | RN50、对应测试集、两个框架 | ModelNet40、ModelNet10 和 ScanObjectNN PB_T50_RS 各得到一组完整预测 |
| 重跑少样本或 ModelNet10 补充实验 | 少样本另需 RN101、作者适配器和 ModelNet40 训练数据。ModelNet10 的 HDF5 对照另需 ModelNet40 数据包 | 末轮适配器结果及训练记录，或相同 908 件物体在不同输入下的分数 |

`results/` 收录本仓库发布的实测摘要、逐物体排名和插图。下文命令创建的 `data/`、`weights/`、`reference/`、`.cache/` 和 `runs/` 均在仓库根目录。重新训练时为新一轮指定新的输出路径，同时可以复用同一协议已有的冻结特征。[发布结果](../results/) · [标准库核验脚本](../tools/verify_results.py)

## 软件环境

ModelNet40 实验运行于 Linux x86-64 和 NVIDIA RTX 3090。Jittor 环境使用 Python 3.8.19、Jittor 1.3.11.0、GCC 9.4、CUDA Toolkit 12.2 和 cuDNN 8。PyTorch 对照使用独立环境，版本为 PyTorch 1.11.0。以下命令的工作目录均为仓库根目录，Shell 为 Bash。[Python 依赖](../requirements/) · [PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/#v1110)

```bash
python3.8 -m venv .venv-jittor
python3.8 -m venv .venv
for env in .venv-jittor .venv; do
  "$env/bin/python" -m pip install --upgrade 'pip<25.1' 'setuptools<71' wheel
done
.venv-jittor/bin/python -m pip install -r requirements/jittor.txt
.venv/bin/python -m pip install 'torch==1.11.0+cu113' 'torchvision==0.12.0+cu113' --extra-index-url https://download.pytorch.org/whl/cu113
.venv/bin/python -m pip install -r requirements/torch.txt
```

RN101 的 Jittor 编码器需要 cuDNN 8。下列命令使用 `PATH` 中的 CUDA 12 系列 `nvcc` 和 NVIDIA 提供的 cuDNN 包，在 `.cache/fewshot/jtcuda/` 建立项目内的库链接。已有 cuDNN 8 安装时，`--cudnn` 可直接传入包含其头文件和库的根目录。[cuDNN 8.9.7](https://pypi.org/project/nvidia-cudnn-cu12/8.9.7.29/)

```bash
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
.venv-jittor/bin/python -m pip install 'nvidia-cudnn-cu12==8.9.7.29'
cudnn_dir="$(.venv-jittor/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cudnn")')"
.venv-jittor/bin/python -m scripts.setup.prepare_cuda --cuda "$CUDA_HOME" --cudnn "$cudnn_dir"
```

## 作者代码、数据与权重

分词器、BPE 词表和 PyTorch 对照取自作者仓库的固定提交，包括该版本的 Dassl3D。ModelNet40 使用 HDF5 划分，包含 9,840 个训练物体和 2,468 个测试物体。[PointCLIP](https://github.com/ZrrSkywalker/PointCLIP/tree/8656f2c0b275962da5efa6b56c691572e564b5b0) · [ModelNet40 数据包和哈希](https://huggingface.co/datasets/Msun/modelnet40/blob/main/modelnet40_ply_hdf5_2048.zip)

```bash
mkdir -p reference/upstream .cache/downloads data weights/clip weights/adapter
git clone https://github.com/ZrrSkywalker/PointCLIP.git reference/upstream/PointCLIP
git -C reference/upstream/PointCLIP checkout --detach 8656f2c0b275962da5efa6b56c691572e564b5b0

archive=.cache/downloads/modelnet40_ply_hdf5_2048.zip
revision=d5dc795541800feeb7a4b3bd3142729a0d2adf7a
curl -fL --retry 3 -o "$archive" "https://huggingface.co/datasets/Msun/modelnet40/resolve/$revision/modelnet40_ply_hdf5_2048.zip"
echo "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7  $archive" | sha256sum -c - && unzip -nq "$archive" -d data
```

解压后应能在 `data/modelnet40_ply_hdf5_2048/` 找到 `shape_names.txt`、`train_files.txt`、`test_files.txt`、HDF5 分片和配套的 `*_id2file.json`。类别索引取 `shape_names.txt` 的行序，测试物体依次按清单的分片顺序、分片内的 HDF5 行序读取，独立用 JSON 文件核对每一行的物体 ID。训练、测试均取各行原存储顺序的前 1,024 个 XYZ。[数据索引代码](../scripts/modelnet40.py)

零样本基线使用 RN50。ModelNet10 的零样本骨干对照另用 RN101，ModelNet40 少样本实验将 RN101 与适配器结合。转换脚本校验权重文件的 SHA-256，导出 Jittor 使用的具名 NumPy 数组。`prepare_fewshot` 同时核对 640 个训练样本的 ID 和类别。[OpenAI CLIP 权重来源](https://github.com/openai/CLIP) · [作者的适配器权重](https://drive.google.com/file/d/1hFswVidomLdYaWZZga6RpWRJW9-JJbHZ/view)

```bash
base=https://openaipublic.blob.core.windows.net/clip/models
rn50=afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762
rn101=8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599
curl -fL --retry 3 "$base/$rn50/RN50.pt" -o weights/clip/RN50.pt
.venv/bin/python -m scripts.setup.convert_rn50

# 下列三行供 RN101 和少样本实验使用
curl -fL --retry 3 "$base/$rn101/RN101.pt" -o weights/clip/RN101.pt
.venv/bin/gdown 'https://drive.google.com/uc?id=1hFswVidomLdYaWZZga6RpWRJW9-JJbHZ' -O weights/adapter/model-best.pth.tar
.venv/bin/python -m scripts.setup.prepare_fewshot
```

## RN50 零样本评估

先用 `chair/chair_0978.ply` 检查零样本投影。PyTorch 将同一批 1,024 个 XYZ 和作者代码生成的六张 128 × 128 深度图写入 `runs/examples/chair_projection/reference.npz`，Jittor 再从这些 XYZ 独立投影。发布记录中六张图的前景像素全都一致，深度最大绝对误差为 4.77 × 10⁻⁷。[六视角投影误差](../results/chair/six_views.json) · [椅子投影对照图](../results/figures/chair_projection.png)

```bash
.venv/bin/python -m scripts.projection.reference
.venv-jittor/bin/python -m scripts.projection.compare
```

随后在 ModelNet40 的全部 2,468 个测试物体上让两框架独立运行投影和图文编码。`repo` 使用默认的 128 × 128、六视角等权配置。`table1` 使用 121 × 121、相机距离 1.6、视角权重 `3,9,5,4,5,4`。比较程序按测试 ID、标签、类别顺序和文本 token 对齐两次输出。[各协议实测摘要](../results/all_protocols.csv) · [论文参数](../src/pointclip_jittor/projection_settings.py)

```bash
.venv/bin/python -m scripts.pytorch.zeroshot_default --output runs/pytorch/zero_reference
.venv/bin/python -m scripts.pytorch.zeroshot_table1 --output-dir runs/pytorch/zero_table1_reference
for protocol in repo table1; do
  .venv-jittor/bin/python -m scripts.zeroshot.evaluate --protocol "$protocol" --output "runs/jittor/zero/$protocol"
  .venv-jittor/bin/python -m scripts.zeroshot.compare "runs/jittor/zero/$protocol"
done
```

### 表 1 的 ModelNet10 和 ScanObjectNN

从公开的 OFF 网格或 HDF5 行重建三个固定测试输入。准备器核对原文件的 SHA-256，在各自的新目录中写入 `test.npz` 和 `manifest.json`。清单记录类别顺序、逐类数量、采点方法，以及点、标签、ID 的哈希。[ModelNet 官方下载页](https://modelnet.cs.princeton.edu/download.html) · [ScanObjectNN 官方划分说明](https://github.com/hkust-vgd/scanobjectnn#h5-files) · [ScanObjectNN 镜像版本](https://huggingface.co/datasets/cminst/ScanObjectNN/commit/6502fadfe7cbc2a59d9a010ea6cddb1ee670a2d2) · [准备器及原始文件校验值](../scripts/datasets/prepare_table1.py)

```bash
raw=data/table1/raw
mkdir -p "$raw"
curl -fL --retry 3 'https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip' -o "$raw/ModelNet10.zip"
.venv/bin/python -m scripts.datasets.prepare_table1 --dataset modelnet10 \
  --source "$raw/ModelNet10.zip" --output data/table1/modelnet10

revision=6502fadfe7cbc2a59d9a010ea6cddb1ee670a2d2
scan="https://huggingface.co/datasets/cminst/ScanObjectNN/resolve/$revision/main_split"
for variant in pb_t50_rs obj_bg; do
  file=test_objectdataset_augmentedrot_scale75.h5
  if [[ $variant == obj_bg ]]; then file=test_objectdataset.h5; fi
  curl -fL --retry 3 "$scan/$file" -o "$raw/$file"
  .venv/bin/python -m scripts.datasets.prepare_table1 --dataset scanobjectnn \
    --source "$raw/$file" --output "data/table1/scanobjectnn_$variant"
done
```

| 数据目录 | 正式测试输入 | 每个物体的输入 |
| --- | --- | --- |
| `modelnet10` | Princeton ModelNet10 官方 test，908 个 CAD 网格 | 按面积采表面点，用物体 ID 固定随机流，取 1,024 个点，映射为 `(-x,z,y)` 后做单位球归一化 |
| `scanobjectnn_pb_t50_rs` | ScanObjectNN main_split，2,882 条带背景的扰动记录 | 保留原坐标轴及背景，取 H5 每行前 1,024 个点并做单位球归一化 |
| `scanobjectnn_obj_bg` | 同一基准的 OBJ_BG，581 条带背景的记录 | 与 PB_T50_RS 相同的处理 |

ModelNet10 按 OFF 相对路径排序，标签沿用准备器中固定的 10 类顺序。ScanObjectNN 保留原始 HDF5 行序，用文件名和行号标识记录，15 个类别沿用数据集规定的索引。PB_T50_RS 的分母是 2,882 条扰动记录。三个输入均从同一份 `test.npz` 提供给两个框架。

以下双卡示例对每个划分先做 8 条记录的小批检查，再评估完整测试集。末尾的 `0 1` 是 Jittor 和 PyTorch 各自的设备号。脚本在同一阶段并行启动两个进程，三个划分依次执行。每个输出目录须为新路径。

```bash
# 使用上文准备的 cuDNN，仅对 Jittor 子进程生效。
export POINTCLIP_JITTOR_CUDNN=1
for split in modelnet10 scanobjectnn_pb_t50_rs scanobjectnn_obj_bg; do
  dataset=modelnet10
  if [[ $split == scanobjectnn_* ]]; then dataset=scanobjectnn; fi
  bash scripts/zeroshot/run_table1.sh "$dataset" "data/table1/$split/test.npz" \
    "runs/table1/my_repeat/$split" 0 1
done
```

小批检查逐项核对输入 XYZ、ID、标签、类名、提示词和 token，并比较 48 张深度图的前景掩码和浮点深度（相对容差 10⁻⁵、绝对容差 10⁻⁶）。检查通过后才运行全量分类。新运行的 `full/comparison/summary.json` 给出正确数、框架一致数及论文差值。仓库中的汇总以 V1 表 1 的 ModelNet10（30.23%）、ModelNet40（20.18%）、ScanObjectNN（15.38%）为参考。OBJ_BG 的 19.28% 来自后作 V2 表 2 的 V1 行，是单独的补充对照。此次统一用 RN50，V2 在 ScanObjectNN 上说明使用了 ViT-B/16。[实测摘要及每行来源](../results/zero_table1.csv) · [V1 表 1](https://arxiv.org/pdf/2112.02413#page=6) · [V2 表 2 与实验设置](https://arxiv.org/pdf/2211.11682#page=6) · [对齐规则](../tools/compare_table1.py)

如果只有一张 GPU，在上面的循环中将设备号改为 `0 0`。脚本检测到两个设备号相同后，会在每个阶段先运行 Jittor，再运行 PyTorch。例如只重跑 ModelNet10 时，可以执行以下命令。

```bash
POINTCLIP_JITTOR_CUDNN=1 bash scripts/zeroshot/run_table1.sh modelnet10 \
  data/table1/modelnet10/test.npz runs/table1/single_gpu/modelnet10 0 0
```

[批量运行脚本](../scripts/zeroshot/run_table1.sh) · [双框架入口](../scripts/zeroshot/table1.py) · [发布时另做的全量投影核验](../results/zero_projection.csv)

### ModelNet10 的采点、坐标轴和视角权重对照

先完成上面的 ModelNet40 解压和 ModelNet10 基线输入准备。以下命令生成 200 个只用于挑选视角权重的训练物体，并为同样的 908 个测试 ID 建立不同输入，以检验采点、坐标轴、归一化和视角权重会怎样影响结果。[OFF 对照准备器](../scripts/datasets/prepare_modelnet10_controls.py) · [HDF5 对照准备器](../scripts/datasets/modelnet10_h5_control.py) · [实测对照表](../results/modelnet10_controls.csv)

```bash
baseline=data/table1/modelnet10/test.npz
controls=data/table1/modelnet10_controls
h5=data/table1/modelnet10_h5
if [[ ! -d "$controls" ]]; then
  .venv/bin/python -m scripts.datasets.prepare_modelnet10_controls \
    --source data/table1/raw/ModelNet10.zip --baseline "$baseline" --output "$controls"
fi
if [[ ! -d "$h5" ]]; then
  .venv/bin/python -m scripts.datasets.modelnet10_h5_control \
    --baseline "$baseline" --h5-root data/modelnet40_ply_hdf5_2048 --output "$h5"
fi
```

OFF 对照形成四组。原采样与独立重采样各保留一份映射后的 `(-x,z,y)` 和一份原生 `(x,y,z)`。同一次采样的两种坐标轴共用完全相同的点和点序。另外两组按同类同名 CAD 取 Stanford HDF5 前 1,024 点，一组使用与 OFF 相同的单位球归一化，一组直接使用原存储坐标。六组保持相同的 908 个测试 ID、标签和类别顺序。

以下命令独立运行一次 RN50 分数提取与搜索。每个物体只做一次六视角编码。将 `backbone` 改为 `RN101` 并从创建新运行目录开始再执行，即可对同一组输入单独校准 RN101。[逐视角打分与搜索](../scripts/zeroshot/modelnet10_controls.py)

```bash
mkdir -p runs/table1
out=$(mktemp -d runs/table1/modelnet10_repeat.XXXXXX)
backbone=RN50
export CUDA_VISIBLE_DEVICES=0
score() (
  source configs/environment/fewshot_cuda.sh &&
    .venv-jittor/bin/python -m scripts.zeroshot.modelnet10_controls score --backbone "$backbone" "$@"
)
score --input "$controls/calibration.npz" --split train --output "$out/calibration.npz"
score_test() {
  score --input "$2" --split test --output "$out/$1.npz"
  tests+=("$1=$out/$1.npz")
}
tests=()
score_test baseline "$baseline"
score_test raw_axes "$controls/test_native_xyz.npz"
score_test resampled "$controls/test_resampled.npz"
score_test resampled_raw "$controls/test_resampled_native_xyz.npz"
score_test h5 "$h5/test_h5.npz"
score_test h5_native "$h5/test_h5_native.npz"
.venv/bin/python -m scripts.zeroshot.modelnet10_controls evaluate \
  --calibration "$out/calibration.npz" --test "${tests[@]}" --output "$out/report"
```

在 `report/summary.json` 与 `predictions.csv` 中按以下口径读数。

| 记录 | 权重来自哪里 | 报告中的含义 |
| --- | --- | --- |
| `paper`、`uniform` | 论文固定权重 `[2,5,7,10,5,6]`、六视角等权 | 两种预先指定的权重。前者为原生 Jittor 前向，`paper_recombined` 用逐视角分数重组这组权重，可检查数值误差。 |
| `train_calibrated` | 官方训练划分每类固定抽 20 个物体，用 200 个标签比较 `{0.25,0.5,0.75,1.0}⁶` 的 4,096 组权重 | 每个骨干各选一组，平分取字典序第一组。固定权重后评测所有测试输入，报告为“带标签校准”，同时列出每类使用的标签数。 |
| `baseline_test_label_oracle_only` | 在基线的 908 个测试标签上搜索同一网格 | 只说明在这批物体及候选网格中最多能命中多少，单列为诊断。 |

论文表 1 给出六个 1–10 的相对权重。要单独检验这个整数范围，下面的命令在 200 个训练物体上穷举 100 万个组合并冻结赢家，再评估测试集，也会另报用测试标签择优的上限。穷举是本次补充实验采用的方法。[V1 表 1](https://arxiv.org/pdf/2112.02413#page=6)

```bash
.venv/bin/python -m scripts.zeroshot.modelnet10_controls dense-grid \
  --calibration "$out/calibration.npz" --test "$out/baseline.npz" --output "$out/dense.json"
```

常规表 1 入口 `scripts.zeroshot.table1` 的 `--backbone` 支持 `RN50`（默认）和 `RN101`。要单独复核固定权重的骨干对照，下例用相同的 OFF 点云分别运行 Jittor 与 PyTorch 的 RN101。

```bash
(source configs/environment/fewshot_cuda.sh &&
  .venv-jittor/bin/python -m scripts.zeroshot.table1 --framework jittor --dataset modelnet10 \
    --backbone RN101 --input "$baseline" --output "$out/rn101_fixed_jittor")
.venv/bin/python -m scripts.zeroshot.table1 --framework pytorch --dataset modelnet10 \
  --backbone RN101 --input "$baseline" --output "$out/rn101_fixed_pytorch"
```

## RN101 少样本训练与评估

在作者的 `trainers/fewshot.py` 旁边打开课程的 [models/fewshot.py](../src/pointclip_jittor/models/fewshot.py)。用原始点云推理时，`FewShotPointCLIP.__call__` 先调用 `encode_views`，再调用 `score_views`。下列实验分阶段执行相同计算，以便复用冻结特征。

| 阶段 | 运行入口 | 进入模型的哪一步 |
| --- | --- | --- |
| 生成特征 | [extract_features.py](../scripts/fewshot/extract_features.py) | 对训练、测试物体或固定椅子分批调用 `encode_views`，保存每件物体的十个 512 维视觉特征 |
| 少样本训练 | [train.py](../scripts/fewshot/train.py) | 根据支持集 ID 读各轮增强特征，调用 `score_views` 和 `smooth_loss`，对 [InterViewAdapter](../src/pointclip_jittor/models/adapter.py) 做梯度更新 |
| 测试与对照 | [evaluate.py](../scripts/fewshot/evaluate.py) | 同一批特征经过相同的 `score_views`，分别传入 `None`、作者适配器或自训适配器 |

每个物体生成十张 224 × 224 深度图。每档支持集取自同一份 16-shot 名单，按类取前 K 个物体。两框架共享冻结特征、批次顺序和每轮增强（种子 1000–1249），各自初始化和训练适配器。批大小为 32，训练 250 轮。优化器为 SGD，动量 0.9，权重衰减 0.0005，标签平滑系数 0.2。首轮学习率为 10⁻⁵，随后从 0.01 按余弦日程衰减。报告末轮模型在全部 2,468 个测试物体上的 Top-1 和 Top-5。[训练 ID](../manifests/modelnet40_16shot_seed2.json) · [十视角特征对照](../results/chair/ten_views.json)

```bash
POINTCLIP_RUN_DIR=runs/jittor/fewshot/16shot bash scripts/fewshot/run.sh all 0
for k in 1 2 4 8; do
  CUDA_VISIBLE_DEVICES=0 bash scripts/fewshot/run_shot.sh "$k" "runs/jittor/multishot/${k}shot"
done
for k in 1 2 4 8 16; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.pytorch.train_adapter \
    --shots "$k" --output "runs/pytorch/paired/${k}shot"
done
CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 .venv/bin/python -m scripts.pytorch.fewshot_raw \
  --trained-root runs/pytorch/paired --output runs/pytorch/fewshot_raw
```

`run.sh all` 先生成十视角椅子对照，再评估作者权重和无适配器的结果，最后训练 16-shot 适配器。Jittor 为 250 轮增强生成一次冻结特征缓存（约 3.1 GiB）。一张卡即可分阶段运行，多卡时可将第一条命令末尾改为 `all 0 1 2 3`，分担特征提取工作。后续四档 Jittor 和五档 PyTorch 共用 `.cache/fewshot-rn101/`，各档训练日志在 `training/history.csv`，末轮测试指标在 `eval/metrics.json`。PyTorch 的原始点云重评命令需要先生成五个 `training/adapter.pt`。[训练顺序](../scripts/fewshot/run.sh) · [原始点云重评](../scripts/pytorch/fewshot_raw.py)

### 从原始点云在线训练 16-shot

完成上文的软件环境、作者代码、ModelNet40 和 RN101 权重准备后，可直接按 [在线训练说明](../tools/online_rn101/) 运行，无需先生成冻结特征缓存。两框架使用同一份 640 个物体的训练清单，每轮重新增强、投影和编码，只更新适配器。[训练与测试汇总](../results/online_rn101/summary.csv) · [250 轮记录](../results/online_rn101/history.csv) · [训练曲线](../results/figures/online_training.png)

## 怎样核对自己的结果

| 想核对的量 | 仓库发布的实测值或记录 | 对应的实验条件 |
| --- | --- | --- |
| 零样本跨数据集 Top-1 | ModelNet10 的 Jittor 为 198/908、PyTorch 为 197/908。ModelNet40 分别为 476/2,468 和 473/2,468。PB_T50_RS 均为 417/2,882。[逐数据集汇总](../results/zero_table1.csv) | 固定各数据集的六视角参数，两个框架分别从相同 XYZ 执行到类别分数。首选类别一致包括两框架同时答错的记录。 |
| 只切换适配器 | 两框架在相同缓存上，无适配器均为 9.60%，作者适配器均为 86.59%。[全部评测口径](../results/all_protocols.csv) | 比较 `shared_features` 中的 `RN101_no_adapter`、`RN101_author`，使用相同的十视角输入与分类提示词。 |
| 独立训练五档与每轮损失 | 共享特征 16-shot 的 Jittor 为 2,106/2,468（85.33%），PyTorch 为 2,099/2,468（85.05%），两者首选相同 2,363 次。[五档汇总](../results/shot_comparison.csv) · [16-shot 逐轮 loss](../results/loss_16shot.csv) | 每档各训练一次，固定种子 2，两个框架各自初始化适配器并采样 dropout。最后一轮的测试结果用于报告。 |
| 从各自编码器重新起跑 | 在 `all_protocols.csv` 按 `input_mode` 查看 `separate_encoders`、`raw_XYZ_repeat` 或 `raw_XYZ_native_precision` 相应行。[各协议实测](../results/all_protocols.csv) | PyTorch 从原始点云用作者编码器重新提取特征。与共享特征实验分别报告，以便看清差异来自哪个阶段。 |

以下命令从四个零样本划分和五档共享特征少样本的逐物体记录重新计算 Top-1、Top-5 和两框架首选一致数。输出列出九组结果，再核对 250 轮损失及 ModelNet10 对照摘要。论文数值保存在零样本汇总的 `paper_percent` 列，自己的重跑指标则从对应的 `runs/` 目录读取。[零样本逐记录排名](../results/zero_predictions.csv) · [五档少样本逐物体排名](../results/predictions.csv) · [ModelNet10 两框架对照](../results/modelnet10_frameworks.csv)

```bash
python3 tools/verify_results.py
```
