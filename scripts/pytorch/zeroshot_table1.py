"""Run the fixed RN50 settings from PointCLIP Table 1 on the complete ModelNet40 test split."""

import argparse
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import ROOT
from scripts.modelnet40 import test_index
from scripts.pytorch import RN50_CHANNELS, RN50_VIEWS, to_numpy

sys.path.insert(0, str(ROOT / 'src'))
from pointclip_jittor.projection_settings import TABLE1


def build_scorer(root, classes, dataset='modelnet40', backbone='RN50'):
    """Use the authors' projection and frozen CLIP with the paper's fixed view weights."""
    import torch

    resolution, distance, view_weights = TABLE1[dataset]
    num_views = len(view_weights)
    upstream = root / 'reference/upstream/PointCLIP'
    sys.path[:0] = [str(upstream), str(upstream / 'Dassl3D')]
    from clip import clip
    from trainers import mv_utils_zs
    from trainers.zeroshot import CUSTOM_TEMPLATES, PointCLIP_ZS, Textual_Encoder

    mv_utils_zs.RESOLUTION = resolution
    mv_utils_zs.TRANS = -distance  # PCViews subtracts the stored Z translation.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    projector = mv_utils_zs.PCViews()
    if backbone not in ('RN50', 'RN101'):
        raise ValueError('Expected RN50 or RN101')
    state = torch.jit.load(str(root / 'weights/clip' / (backbone + '.pt')), map_location='cpu').state_dict()
    model = clip.build_model(state).cuda().eval()
    del state

    # The upstream key selects the prompt template; the input classes below select the dataset.
    cfg = SimpleNamespace(DATASET=SimpleNamespace(NAME='ModelNet40'),
                          MODEL=SimpleNamespace(PROJECT=SimpleNamespace(NUM_VIEWS=num_views)))
    prompts = [CUSTOM_TEMPLATES['ModelNet40'].format(c.replace('_', ' ')) for c in classes]
    tokens = torch.cat([clip.tokenize(p) for p in prompts])
    repeated = Textual_Encoder(cfg, classes, model).eval()()
    feature_dim = model.text_projection.shape[1]
    flat_text = repeated / repeated.norm(dim=-1, keepdim=True)
    scale = model.logit_scale.exp()
    weights = torch.tensor(view_weights, dtype=torch.float32, device='cuda').reshape(1, num_views, 1)
    common = dict(protocol=np.array('table1'), resolution=resolution, camera_distance=distance,
                  view_weights=np.array(view_weights), tokens=to_numpy(tokens), logit_scale=to_numpy(scale),
                  text_features=to_numpy(repeated[:, :feature_dim]), text_features_repeated=to_numpy(flat_text))

    def score(points, return_depth=False):
        depth = None
        view_source = projector
        if return_depth:
            # Feed these exact native maps into upstream's RGB expansion and resize.
            depth = projector.get_img(points)
            view_source = SimpleNamespace(get_img=lambda _: depth)
        images = PointCLIP_ZS.mv_proj(view_source, points).to(model.dtype)
        raw = model.visual(images)
        unit = (raw / raw.norm(dim=-1, keepdim=True)).reshape(-1, num_views, feature_dim)
        weighted = (unit * weights).reshape(len(points), -1).to(model.dtype)
        logits = (scale * weighted) @ flat_text.t()
        return logits, raw, unit, depth

    return score, common, prompts


def run(args):
    import h5py
    import torch

    classes, ids, labels, shards = test_index(args.root / 'data/modelnet40_ply_hdf5_2048')
    out = args.root / args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    score, common, _ = build_scorer(args.root, classes)
    scores, count, step = [], 0, 0
    clock = perf_counter()
    print('Scoring {} objects with {}px depth maps and weights {}'.format(
        len(ids), common['resolution'], common['view_weights']), flush=True)
    for path in shards:
        with h5py.File(str(path), 'r') as h5:
            xyz = h5['data']
            for start in range(0, len(xyz), args.batch_size):
                points = torch.from_numpy(xyz[start:start + args.batch_size, :1024, :].astype(np.float32)).cuda()
                logits, raw, unit, _ = score(points)
                values = to_numpy(logits)
                if values.shape != (len(points), len(classes)) or not np.isfinite(values).all():
                    raise ValueError('Invalid logits at test index {}'.format(count))
                scores.append(values)
                end = count + len(points)
                if args.chair and 'chair/chair_0978.ply' in ids[count:end]:
                    chair = int(np.flatnonzero(ids[count:end] == 'chair/chair_0978.ply')[0])
                    np.savez(out / 'chair.npz', **common, view_features_normalized=to_numpy(unit[chair]),
                             view_features=to_numpy(raw.reshape(-1, RN50_VIEWS, RN50_CHANNELS)[chair]),
                             logits=values[chair:chair + 1], predictions=values[chair:chair + 1].argmax(1),
                             sample_ids=ids[count + chair:count + chair + 1], labels=labels[count + chair:count + chair + 1])
                count, step = end, step + 1
                if step == 1 or step % 25 == 0 or count == len(ids):
                    print('Scored {}/{} in {:.1f}s'.format(count, len(ids), perf_counter() - clock), flush=True)

    if count != len(ids):
        raise ValueError('Test sample coverage differs from the ModelNet40 index')
    logits = np.concatenate(scores)
    predictions = logits.argmax(axis=1)
    np.savez(out / 'predictions.npz', **common, logits=logits, predictions=predictions, labels=labels,
             sample_ids=ids, classnames=np.array(classes))
    correct = int((predictions == labels).sum())
    print('Table 1 PyTorch top-1: {}/{} = {:.2f}%. {}'.format(correct, count, 100 * correct / count, out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--batch-size', type=int, default=8, help='Number of point clouds per batch')
    parser.add_argument('--output-dir', type=Path, default=Path('runs/pytorch/zero_table1_reference'))
    parser.add_argument('--chair', action='store_true', help='Save the chair_0978 intermediate embeddings')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    import torch
    with torch.no_grad():
        run(args)


if __name__ == '__main__':
    main()
