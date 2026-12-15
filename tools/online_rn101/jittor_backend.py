"""Online PointCLIP training: frozen FP32 Jittor encoders and a trainable adapter."""
from pathlib import Path

import jittor as jt
import numpy as np

from pointclip_jittor.models.adapter import InterViewAdapter
from pointclip_jittor.models.fewshot import FewShotPointCLIP, score_views, smooth_loss


class JittorBackend:
    version = str(jt.__version__)

    def __init__(self, root, classes, seed):
        self.encoder = FewShotPointCLIP(
            root / "weights/clip/RN101.npz", classes, root / "reference/upstream/PointCLIP"
        )
        self.encoder.visual.eval()
        self.text_raw = self.as_numpy(self.encoder.text_raw)
        self.text = self.encoder.class_vectors.stop_grad()
        self.scale = float(self.encoder.scale)

        # Reset after tower construction to match the cached-feature trainer's initialization.
        jt.set_global_seed(seed)
        self.head = InterViewAdapter()
        self.head.train()
        trainable = [p for p in self.head.parameters() if not p.is_stop_grad()]
        self.params = sum(int(p.numel()) for p in trainable)
        self.lr = jt.array([1e-5]).float32().stop_grad()
        self.optimizer = jt.optim.SGD(trainable, lr=self.lr, momentum=0.9, weight_decay=5e-4)

    def encode(self, xyz):
        with jt.no_grad():
            features, _ = self.encoder.encode_views(jt.array(xyz))
            # Materialize the lazy graph on device without a round trip through NumPy.
            return features.detach().stop_grad().sync()

    @staticmethod
    def as_numpy(tensor):
        return tensor.numpy().astype(np.float32, copy=True)

    def start_epoch(self, lr):
        self.head.train()
        self.lr.update(jt.array([lr]).float32())

    def step(self, features, y_np):
        target = jt.array(y_np).int32()
        logits = score_views(features, self.text, self.scale, self.head)
        loss = smooth_loss(logits, target)
        correct = (jt.argmax(logits, dim=1)[0] == target).sum()
        self.optimizer.step(loss)
        return float(loss.item()), int(correct.item())

    def predict(self, features):
        self.head.eval()
        with jt.no_grad():
            return self.as_numpy(score_views(features, self.text, self.scale, self.head))

    @staticmethod
    def sync():
        jt.sync_all(True)

    def save(self, path: Path):
        state = {name: value.numpy() for name, value in self.head.state_dict().items()}
        if not all(np.isfinite(value).all() for value in state.values()):
            raise FloatingPointError("Non-finite Jittor adapter checkpoint")
        np.savez(path, **state)


def build(root: Path, classes, seed: int):
    jt.flags.use_cuda = 1
    jt.flags.use_tensorcore = 0
    if not jt.flags.use_cuda or not getattr(jt.compile_extern, "cudnn_ops", None):
        raise RuntimeError("Online RN101 requires CUDA and cuDNN. Source configs/environment/fewshot_cuda.sh.")
    return JittorBackend(root, classes, seed)
