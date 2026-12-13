"""PointCLIP V1 on ModelNet40: ten depth views, frozen RN101 and an optional adapter."""
import jittor as jt
from jittor import nn
import numpy as np

from ..encoders.text import FEWSHOT_TEMPLATE, TextEncoder, tokenize_modelnet40
from ..encoders.visual import ModifiedResNet
from ..encoders.weights import load_tower
from ..geometry.views import project_fewshot_views


VIEWS = 10
CHANNELS = 512


class FewShotPointCLIP:
    """Encode fixed class prompts once, then classify batches of XYZ point clouds."""

    def __init__(self, weight_file, classes, upstream):
        with jt.no_grad():
            self.visual = ModifiedResNet("RN101")
            text = TextEncoder(embed_dim=CHANNELS)
            with np.load(weight_file, allow_pickle=False) as weights:
                load_tower(self.visual, weights, "visual.")
                load_tower(text, weights, "")
                self.scale = float(np.exp(weights["logit_scale"].astype(np.float32)).item())
            self.tokens = tokenize_modelnet40(classes, upstream, FEWSHOT_TEMPLATE)
            self.text_raw = text(self.tokens).sync()
            self.class_vectors = class_weights(self.text_raw).sync()

    def encode_views(self, points):
        """Return raw [B,10,512] CLIP features and the corresponding [B*10,224,224] depths."""
        with jt.no_grad():
            depths = project_fewshot_views(points).reshape(points.shape[0] * VIEWS, 224, 224)
            images = depths.unsqueeze(1).repeat(1, 3, 1, 1)
            features = self.visual(images).reshape(points.shape[0], VIEWS, CHANNELS)
        return features, depths

    def __call__(self, points, *, adapter):
        """Pass a trained InterViewAdapter for few-shot logits, or None for the ablation."""
        features, _ = self.encode_views(points)
        return score_views(features, self.class_vectors, self.scale, adapter)


def unit_rows(x):
    return x / (x * x).sum(dim=-1, keepdims=True).sqrt()


def class_weights(text):
    """Repeat each class embedding across ten views and normalize the whole row."""
    if tuple(text.shape) != (40, CHANNELS):
        raise ValueError("Expected 40 unnormalized RN101 text features of width 512")
    return unit_rows(text.repeat(1, VIEWS))


def score_views(features, text, logit_scale, adapter=None):
    """Same classifier for newly encoded views and saved [B,10,512] feature batches."""
    weights = class_weights(text) if tuple(text.shape) == (40, CHANNELS) else text
    if tuple(weights.shape) != (40, VIEWS * CHANNELS):
        raise ValueError("Expected text [40,512] or normalized repeated embeddings [40,5120]")
    if features.ndim != 3 or tuple(features.shape[1:]) != (VIEWS, CHANNELS):
        raise ValueError("Expected raw RN101 view features [batch,10,512]")
    image = features.reshape(features.shape[0], VIEWS * CHANNELS) if adapter is None else adapter(features)
    return (unit_rows(image) * logit_scale) @ weights.transpose(1, 0)


def smooth_loss(logits, target):
    """Authors' label smoothing: 0.8 on the target and 0.2 shared by the other classes."""
    log_probs = nn.log_softmax(logits, dim=1)
    positive = log_probs.gather(1, target.reshape(-1, 1)).reshape(-1)
    return -(0.8 * positive + (0.2 / (logits.shape[1] - 1)) * (log_probs.sum(1) - positive)).mean()
