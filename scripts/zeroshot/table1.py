"""Run PointCLIP Table 1 using a prepared ModelNet10 or ScanObjectNN test set."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from scripts import ROOT
from scripts.datasets.prepare_table1 import file_hash

sys.path.insert(0, str(ROOT / "src"))
from pointclip_jittor.projection_settings import TABLE1


def read_test_set(path, dataset):
    with np.load(path, allow_pickle=False) as data:
        points = data["points"]
        labels = data["labels"].reshape(-1)
        ids = data["sample_ids"].astype(str)
        classes = data["classnames"].astype(str)
    count = len(points)
    expected_classes = 10 if dataset == "modelnet10" else 15
    if classes.shape != (expected_classes,) or len(set(classes)) != expected_classes:
        raise ValueError("Unexpected class index for {}".format(dataset))
    if points.dtype != np.float32 or points.shape != (count, 1024, 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite float32 XYZ in [objects,1024,3] order")
    if ids.shape != (count,) or len(set(ids)) != count or labels.shape != (count,):
        raise ValueError("Invalid or duplicate sample identifiers or misaligned labels")
    if not np.issubdtype(labels.dtype, np.integer) or not np.array_equal(np.unique(labels), np.arange(expected_classes)):
        raise ValueError("The test split must cover all classes in the supplied index")
    if dataset == "modelnet10" and count != 908:
        raise ValueError("The complete ModelNet10 test split contains 908 objects")
    return points, labels, ids, classes


def select_rows(labels, audit_size=None):
    if audit_size is None:
        return np.arange(len(labels))
    if not 1 <= audit_size <= len(labels):
        raise ValueError("Audit size must be between one and the dataset length")
    classes = np.unique(labels)
    classes = classes[np.linspace(0, len(classes) - 1, min(audit_size, len(classes)), dtype=int)]
    rows = [int(np.flatnonzero(labels == label)[0]) for label in classes]
    if len(rows) < audit_size:
        remaining = np.setdiff1d(np.arange(len(labels)), rows)
        rows.extend(remaining[:audit_size - len(rows)])
    return np.array(rows, dtype=np.int64)


def pytorch_backend(dataset, classes, backbone="RN50"):
    import torch
    from scripts.pytorch import to_numpy
    from scripts.pytorch.zeroshot_table1 import build_scorer

    scorer, metadata, prompts = build_scorer(ROOT, classes, dataset, backbone)

    def predict(xyz, audit):
        points = torch.from_numpy(xyz).cuda()
        scores, _, features, depth = scorer(points, return_depth=audit)
        recorded = {}
        if audit:
            recorded = dict(points=to_numpy(points), depth=to_numpy(depth), view_features=to_numpy(features))
        return to_numpy(scores), recorded

    return predict, metadata["tokens"], metadata["text_features"], prompts, str(torch.__version__)


def jittor_backend(dataset, classes, backbone="RN50"):
    import jittor as jt
    from pointclip_jittor.encoders.text import MODELNET40_TEMPLATE
    from pointclip_jittor.models.zeroshot import ZeroShotPointCLIP

    model = ZeroShotPointCLIP(ROOT / "weights/clip" / (backbone + ".npz"), classes, ROOT / "reference/upstream/PointCLIP",
                              "table1", dataset=dataset, eager_pixel_rounding=True, backbone=backbone)
    prompts = [MODELNET40_TEMPLATE.format(name.replace("_", " ")) for name in classes]

    def predict(xyz, audit):
        points = jt.array(xyz)
        recorded = {}
        if audit:
            scores, features, depth = model(points, return_depth=True)
            recorded = dict(points=points.numpy(), depth=depth.numpy(), view_features=features.numpy())
        else:
            scores, _ = model(points)
        return scores.numpy(), recorded

    return predict, model.tokens.numpy(), model.text_raw.numpy(), prompts, str(jt.__version__)


def run(args):
    points, labels, ids, classes = read_test_set(args.input, args.dataset)
    rows = select_rows(labels, args.audit_size if args.audit else None)
    args.output.mkdir(parents=True, exist_ok=False)
    resolution, distance, weights = TABLE1[args.dataset]
    print("{} {}: {} objects, {} views at {}px; output {}".format(
        args.dataset, args.framework, len(rows), len(weights), resolution, args.output), flush=True)
    started = perf_counter()
    build = pytorch_backend if args.framework == "pytorch" else jittor_backend
    backbone = args.backbone
    predict, tokens, text, prompts, version = build(args.dataset, classes.tolist(), backbone)
    outputs, recorded, digest = [], {}, hashlib.sha256()
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start:start + args.batch_size]
        xyz = np.ascontiguousarray(points[batch_rows])
        scores, evidence = predict(xyz, args.audit)
        if scores.shape != (len(xyz), len(classes)) or not np.isfinite(scores).all():
            raise ValueError("Invalid logits at output row {}".format(start))
        outputs.append(scores.copy())
        if args.audit:
            np.testing.assert_array_equal(evidence["points"], xyz)
            evidence["depth"] = evidence["depth"].reshape(len(xyz), 6, resolution, resolution)
            for name, value in evidence.items():
                if not np.isfinite(value).all():
                    raise ValueError("Invalid intermediate " + name)
                recorded.setdefault(name, []).append(value.copy())
        digest.update(xyz.tobytes())
        count = start + len(xyz)
        if start == 0 or count == len(rows) or (start // args.batch_size + 1) % 25 == 0:
            print("Scored {}/{} in {:.1f}s".format(count, len(rows), perf_counter() - started), flush=True)
    logits = np.concatenate(outputs)
    ranks = np.argsort(-logits, axis=1, kind="stable")
    truth = labels[rows]
    correct = int(np.count_nonzero(ranks[:, 0] == truth))
    top5 = int((ranks[:, :5] == truth[:, None]).any(axis=1).sum())
    extra = {name: np.concatenate(batches) for name, batches in recorded.items()}
    if args.audit:
        extra["text_features"] = text
    np.savez_compressed(args.output / "predictions.npz", **extra, logits=logits, predictions=ranks[:, 0],
                        labels=truth, sample_rows=rows, sample_ids=ids[rows], classnames=classes, tokens=tokens,
                        prompts=np.array(prompts), dataset=args.dataset, framework=args.framework, protocol="table1",
                        resolution=resolution, camera_distance=distance, view_weights=weights, batch_size=args.batch_size,
                        backbone=backbone, input_sha256=digest.hexdigest(), input_file_sha256=file_hash(args.input))
    metrics = dict(dataset=args.dataset, framework=args.framework, framework_version=version, protocol="table1", backbone=backbone,
                   stage="audit" if args.audit else "full", objects=len(rows), correct=correct, top5_correct=top5,
                   top1_percent=100 * correct / len(rows), top5_percent=100 * top5 / len(rows),
                   batch_size=args.batch_size, seconds=round(perf_counter() - started, 2))
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Top-1 {}/{} = {:.2f}%; top-5 {:.2f}%".format(correct, len(rows), metrics["top1_percent"],
                                                        metrics["top5_percent"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("pytorch", "jittor"), required=True)
    parser.add_argument("--dataset", choices=("modelnet10", "scanobjectnn"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Prepared full test NPZ")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backbone", choices=("RN50", "RN101"), default="RN50")
    parser.add_argument("--audit", action="store_true", help="Save class-balanced probes and their six native depth maps")
    parser.add_argument("--audit-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.framework == "pytorch":
        import torch
        with torch.no_grad():
            run(args)
    else:
        for key in ("use_mkl", "use_cutt", "use_cutlass", "use_nccl"):
            os.environ.setdefault(key, "0")
        os.environ.setdefault("conv_opt", "1")
        os.environ.setdefault("cache_name", "pointclip_projection")
        import jittor as jt
        jt.flags.use_cuda = 1
        jt.flags.use_tensorcore = 1
        with jt.no_grad():
            run(args)


if __name__ == "__main__":
    main()
