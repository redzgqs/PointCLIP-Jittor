"""PointCLIP V1: fixed six-view projection and CLIP image–text classification."""
import jittor as jt
from jittor import nn
import numpy as np

from ..encoders.text import TextEncoder, tokenize_modelnet40
from ..encoders.visual import ModifiedResNet
from ..encoders.weights import load_tower
from ..geometry.views import project_views
from ..projection_settings import TABLE1


def normalize(x):
    return x / (x * x).sum(dim=-1, keepdims=True).sqrt()


PROTOCOLS = {
    "repo": (128, (1, 1, 1, 1, 1, 1)),
    "table1": (TABLE1["modelnet40"].resolution, TABLE1["modelnet40"].weights),
}


class ZeroShotPointCLIP:
    def __init__(self, weight_file, classes, upstream, protocol="repo", *, dataset="modelnet40",
                 eager_pixel_rounding=False, backbone="RN50"):
        self.resolution, self.relative_weights = PROTOCOLS[protocol]
        self.distance = 1.6
        if protocol == "table1":
            self.resolution, self.distance, self.relative_weights = TABLE1[dataset]
        self.eager_pixel_rounding = eager_pixel_rounding
        self.view_weights = jt.array(self.relative_weights).float32().reshape(1, 6, 1)
        self.visual = ModifiedResNet(backbone)
        self.feature_dim = self.visual.output_dim
        text = TextEncoder(embed_dim=self.feature_dim)
        with np.load(weight_file, allow_pickle=False) as weights:
            load_tower(self.visual, weights, "visual.")
            load_tower(text, weights, "")
            self.scale = float(np.exp(weights["logit_scale"].astype(np.float32)).item())
        self.tokens = tokenize_modelnet40(classes, upstream)
        self.text_raw = text(self.tokens).sync()
        self.class_vectors = normalize(self.text_raw.repeat(1, 6)).sync()

    def __call__(self, points, *, return_depth=False):
        # 把每个点云投影成 6 张深度图
        depths = project_views(points, resolution=self.resolution, distance=self.distance,
                               eager_pixel_rounding=self.eager_pixel_rounding)
        # 把深度图整理成 CLIP 能接收的格式
        maps = nn.interpolate(depths.unsqueeze(1), size=(224, 224), mode="bilinear",
                              align_corners=True)
        images = maps.repeat(1, 3, 1, 1)
        # 为每个视角提取一个视觉向量
        visual = self.visual(images)
        features = normalize(visual).reshape(points.shape[0], 6, self.feature_dim)
        # 按视角加权，再和类别文本计算匹配分数
        weighted = (features * self.view_weights).reshape(points.shape[0], 6 * self.feature_dim)
        scores = (self.scale * weighted) @ self.class_vectors.transpose(1, 0)
        if return_depth:
            return scores, features, depths
        return scores, features
