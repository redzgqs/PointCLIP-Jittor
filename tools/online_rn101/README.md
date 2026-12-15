# 从原始点云训练 PointCLIP 16-shot

PyTorch 和 Jittor 都从 ModelNet40 的[同一份训练清单](../../manifests/modelnet40_16shot_seed2.json)读取 640 个物体。每一轮都重新增强点云、投影十个视角并用冻结的 RN101 编码，不读取或保存训练用的视觉特征缓存。文本编码器同样冻结，只有跨视角适配器的 5,513,226 个参数参与更新。

## 250 轮训练结果

| 框架 | 训练及末轮保存 | 整卡峰值显存 | 末轮训练损失 | 测试 Top-1 | 测试 Top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch 1.11.0 | 46 分 54 秒 | 6,900 MiB | 1.27343 | 2,086 / 2,468（84.52%） | 96.80% |
| Jittor 1.3.11.0 | 33 分 22 秒 | 10,538 MiB | 1.27973 | 2,108 / 2,468（85.41%） | 97.00% |

两个框架分别在两张 RTX 3090 上同时运行，各训练一次。固定种子为 2，训练样本、原始点云、每轮增强结果和批次顺序的 SHA-256 均一致。每个框架完成 5,000 次更新，处理 16 万个增强点云和 160 万张深度图。测试只使用第 250 轮保存的模型。

本次 Jittor 少用 811.28 秒，测试多答对 22 个物体，峰值显存高出 3,638 MiB。时间差主要来自包含数据传输、投影、视觉编码和同步的阶段，PyTorch 为 2,632.46 秒，Jittor 为 1,822.58 秒。两边更新适配器各用约 18.7 秒。这是单次测量，无法据此判断其他设备或随机种子下的差异。

![在线训练用时、损失曲线与分段耗时](../../results/figures/online_training.png)

[实测汇总](../../results/online_rn101/summary.csv) · [逐轮训练记录](../../results/online_rn101/history.csv) · [逐物体前五名](../../results/online_rn101/predictions.csv)

复核准确率时，按框架将每行的 `truth` 与 `rank1` 比较，或检查它是否出现在 `rank1` 至 `rank5` 中，再将命中行数除以 2,468。汇总表中的 `train_and_save_s` 包含保存权重的时间，逐轮表最后一行的累计时间截至末轮训练结束。

## 按执行顺序阅读

1. [run.sh](run.sh) 从仓库根目录启动两个独立进程，每个进程使用一张空闲卡，以 GPU UUID 固定物理设备。
2. [train.py](train.py) 的 `main` 读取原始 XYZ，`probe` 先比较清单前 32 个物体的输入、标签、十视角特征和文本向量。探针只用于查错，不参与更新。单独执行某个后端时可以省略 `--paired`。
3. `fit` 按轮对原始点云进行增强，使用 1000 至 1249 的增强种子。打乱顺序后分为 20 批，每批 32 个物体。每次 `encode` 都重新投影出 320 张深度图并编码，`step` 仅更新跨视角适配器，本批特征用完即丢弃。
4. [pytorch_backend.py](pytorch_backend.py) 调用原作者的投影器和适配器，[jittor_backend.py](jittor_backend.py) 调用仓库已有的 Jittor 投影、视觉编码和适配器。两边统一 FP32，关闭 TF32，各自原生初始化和采样 Dropout。
5. 第 250 轮结束后保存权重，重新编码相同的探针核对冻结特征。随后 `evaluate` 首次读取测试数据，使用最终权重和 2,468 个测试物体，报告 Top-1 与 Top-5。

## 运行

先按[复现指南](../../docs/reproduction.md)的“软件环境”和“作者代码、数据与权重”两节准备两个虚拟环境、cuDNN、上游代码、ModelNet40 HDF5 和 `weights/clip/RN101.npz`。在线训练从头初始化适配器。确认 Linux 环境能运行 `nvidia-smi` 和 `stdbuf`，从仓库根目录用 Bash 指定全新输出目录和两张空闲卡。下例使用 0 号卡跑 PyTorch，1 号卡跑 Jittor。

```bash
nvidia-smi
out=runs/online/$(date +%Y%m%d_%H%M%S)_rn101_s2
bash tools/online_rn101/run.sh "$out" 0 1
```

双卡模式下，两个进程各自写入 `pytorch.log` 和 `jittor.log`。训练前，每个进程最多等待对方 360 秒完成小批对齐准备。结束后，`status.txt` 中的 `pytorch=0 jittor=0` 表示两边均成功。

如果只有一张卡，或 Jittor 首次编译耗时较长，可以按以下命令依次运行。两次采用同一个新的父目录，分别写入 `pytorch/` 和 `jittor/`。该方式不会等待另一个后端，可在跑完后比较两份 `probe.npz`。

```bash
out=runs/online/$(date +%Y%m%d_%H%M%S)_single
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -u tools/online_rn101/train.py pytorch --output "$out"
(
    source configs/environment/fewshot_cuda.sh || exit 1
    .venv-jittor/bin/python -u tools/online_rn101/train.py jittor --output "$out"
)
```

## 计时与输出

- `train_and_save_s` 从第 1 轮增强前计到第 250 轮权重写完。包含训练期间的首次执行开销、增强、记录输入哈希、数据传输、同步、投影、视觉编码、损失、梯度更新及写日志。启动、读入原始点云、类别文本计算、对齐探针和测试均单列或排除。
- `history.csv` 逐轮记录累计时间及增强、编码和适配器更新的分段时间。编码含输入切片和传输，更新含标签传输、损失及正确数回读。同步用于分段计时，不能把这些时间理解为单个 CUDA 算子耗时。
- `memory_mib.csv` 在训练与保存期间每 50 毫秒采样整卡显存，包含框架预留的显存，峰值可能遗漏很短的瞬时分配。
- `adapter.pt` 或 `adapter.npz` 为本次训练的末轮模型。`metrics.json` 与 `predictions.npz` 保存末轮测试指标和逐物体分类分数。测试耗时不计入训练时间。
