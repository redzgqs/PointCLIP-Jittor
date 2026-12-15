# PointCLIP-Jittor

本项目使用 Jittor 复现 [PointCLIP](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_PointCLIP_Point_Cloud_Understanding_by_CLIP_CVPR_2022_paper.html)（CVPR 2022），并与 [作者的 PyTorch 实现](https://github.com/ZrrSkywalker/PointCLIP) 进行对照。PointCLIP 将三维点云投影为多视角深度图，再用 CLIP 比较图像与类别文本的相似度，识别物体类别。

- **零样本分类**　在 ModelNet10、ModelNet40 和 ScanObjectNN 上直接评估预训练模型。
- **少样本分类**　在 ModelNet40 上每类选取 1、2、4、8 或 16 个样本，冻结 CLIP，仅训练跨视角适配器。

在 ModelNet40 的 16-shot 实验中，两个框架使用相同的冻结特征独立训练适配器，Top-1 准确率分别为 **Jittor 85.33%** 和 **PyTorch 85.05%**。

在同一批样本上做 [16-shot 在线训练](tools/online_rn101/) 时，每轮都从原始点云重新投影并用冻结的 RN101 编码。训练 250 轮后，Jittor 测试 Top-1 为 **85.41%**（33 分 22 秒），PyTorch 为 **84.52%**（46 分 54 秒）。两者各用一张 RTX 3090 训练一次，计时包含末轮权重保存。

[复现指南](docs/reproduction.md) · [源码导读](docs/code-walkthrough.md) · [实验结果](results/)
