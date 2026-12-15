"""Train the upstream adapter while encoding each augmented XYZ batch online."""
from pathlib import Path

import numpy as np
import torch

from scripts.pytorch.train_adapter import classify, text_weights, upstream_model


@torch.no_grad()
def frozen_clip(root, classes):
    # upstream_model() has already put PointCLIP and Dassl3D on the import path.
    from clip import clip
    from trainers.fewshot import CUSTOM_TEMPLATES

    with np.load(root / "weights/clip/RN101.npz", allow_pickle=False) as src:
        state = {key: torch.from_numpy(src[key]) for key in src.files}
    tower = clip.build_model(state.copy()).float()
    # The original CLIP builder converts some weights to FP16. Restore the archive.
    tower.load_state_dict({k: state[k] for k in tower.state_dict()}, strict=True)
    tower.requires_grad_(False).cuda().eval()
    template = CUSTOM_TEMPLATES["ModelNet40"]
    tokens = torch.cat([clip.tokenize(template.format(c.replace("_", " "))) for c in classes])
    text = tower.encode_text(tokens.cuda()).cpu().numpy()
    return tower.visual, text, tower.logit_scale.exp().item()


class OnlineAdapter:
    version = str(torch.__version__)

    def __init__(self, root, classes, seed):
        # Initialize the head first, using the same RNG sequence as cached training.
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.head, self.criterion = upstream_model()
        self.params = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        self.optimizer = torch.optim.SGD(self.head.parameters(), lr=1e-5, momentum=0.9, weight_decay=5e-4)
        self.visual, self.text_raw, self.scale = frozen_clip(root, classes)
        self.weights = text_weights(self.text_raw)
        from trainers.mv_utils_fs import PCViews
        self.projector = PCViews()
        torch.cuda.empty_cache()
        torch.cuda.manual_seed_all(seed)

    @torch.no_grad()
    def encode(self, xyz):
        depth = self.projector.get_img(torch.from_numpy(xyz).cuda())
        images = depth.unsqueeze(1).repeat(1, 3, 1, 1)
        return self.visual(images).reshape(len(xyz), 10, 512)

    @staticmethod
    def as_numpy(tensor):
        return tensor.detach().cpu().numpy().copy()

    def start_epoch(self, lr):
        self.head.train()
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self, features, y_np):
        target = torch.as_tensor(y_np, device="cuda", dtype=torch.long)
        logits = classify(features, self.weights, self.scale, self.head)
        loss = self.criterion(logits, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return loss.item(), int((logits.detach().argmax(1) == target).sum().item())

    @torch.no_grad()
    def predict(self, features):
        self.head.eval()
        return self.as_numpy(classify(features, self.weights, self.scale, self.head))

    @staticmethod
    def sync():
        torch.cuda.synchronize()

    def save(self, path: Path):
        state = {k: v.detach().cpu() for k, v in self.head.state_dict().items()}
        torch.save(state, str(path.with_suffix(".pt")))


def build(root: Path, classes, seed: int):
    if not (torch.cuda.is_available() and torch.backends.cudnn.is_available() and torch.backends.cudnn.enabled):
        raise RuntimeError("Online RN101 training requires CUDA and cuDNN")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return OnlineAdapter(root, classes, seed)
