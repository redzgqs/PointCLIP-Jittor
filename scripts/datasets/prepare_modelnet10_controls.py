"""Prepare independent surface samples, paired axis controls, and a train-only calibration split."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np

from scripts.datasets.prepare_table1 import (
    MODELNET_CLASSES, MODELNET_SHA256, MODELNET_URL, POINT_COUNT, file_hash, sample_off,
)


BASELINE_PREFIX = "pointclip-table1-v1/"
RESAMPLE_PREFIX = "pointclip-modelnet10-control-seed-1/"
SPLIT_SEED = 20261129


def native_xyz(mapped):
    """Invert (-x,z,y) exactly: all 1,024 normalized points keep their original index."""
    native = mapped[..., [0, 2, 1]].copy()
    native[..., 0] *= -1
    return np.ascontiguousarray(native)


def official_ids(archive, split):
    pattern = re.compile(r"ModelNet10/(\w+)/" + split + r"/\1_\d+\.off")
    ids = [name[len("ModelNet10/"):] for name in sorted(archive.namelist()) if pattern.fullmatch(name)]
    expected = 3991 if split == "train" else 908
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError(f"Incomplete official {split} split")
    return ids


def calibration_ids(ids, per_class):
    rng = np.random.Generator(np.random.PCG64(SPLIT_SEED))
    chosen = []
    for name in MODELNET_CLASSES:
        pool = [sample_id for sample_id in ids if sample_id.startswith(name + "/")]
        selected = rng.choice(len(pool), size=per_class, replace=False)
        chosen.extend(pool[i] for i in selected)
    return sorted(chosen)


def metadata(points, labels, ids):
    return {
        "count": len(ids),
        "points_sha256": hashlib.sha256(points.astype("<f4", copy=False).tobytes()).hexdigest(),
        "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels.astype("<i8", copy=False).tobytes()).hexdigest(),
        "counts_by_class": dict(zip(MODELNET_CLASSES, np.bincount(labels).tolist())),
    }


def prepare(source, baseline, stage, per_class):
    if file_hash(source) != MODELNET_SHA256:
        raise ValueError("ModelNet10.zip does not match the official source used by the baseline")
    prior = json.loads(baseline.with_name("manifest.json").read_text(encoding="utf-8"))
    if prior["source_sha256"] != MODELNET_SHA256:
        raise ValueError("Baseline manifest refers to a different archive")
    with ZipFile(source) as archive, np.load(baseline, allow_pickle=False) as data:
        test_ids = official_ids(archive, "test")
        train_ids = calibration_ids(official_ids(archive, "train"), per_class)
        test_mesh_names = {Path(x).name for x in test_ids}
        if any(Path(x).name in test_mesh_names for x in train_ids):
            raise ValueError("Calibration and test include a common mesh")
        classes = np.asarray(MODELNET_CLASSES)
        test_labels = np.asarray([MODELNET_CLASSES.index(x.split("/")[0]) for x in test_ids], dtype=np.int64)
        train_labels = np.asarray([MODELNET_CLASSES.index(x.split("/")[0]) for x in train_ids], dtype=np.int64)
        points = data["points"]
        np.testing.assert_array_equal(test_ids, data["sample_ids"])
        np.testing.assert_array_equal(test_labels, data["labels"])
        np.testing.assert_array_equal(classes, data["classnames"])
        if points.dtype != np.float32 or points.shape != (len(test_ids), POINT_COUNT, 3):
            raise ValueError("Expected baseline float32 XYZ with shape (908, 1024, 3)")
        baseline_meta = metadata(points, test_labels, test_ids)
        if any(baseline_meta[key] != prior[key] for key in ("points_sha256", "labels_sha256", "sample_ids_sha256")):
            raise ValueError("Baseline payload differs from its manifest")

        def sample(ids, prefix):
            return np.stack([sample_off(archive.read("ModelNet10/" + x), x, seed_prefix=prefix) for x in ids])

        records = {"test_baseline": dict(baseline_meta, split="test", axes="(-x,z,y)", seed_prefix=BASELINE_PREFIX)}

        def save(name, xyz, labels, ids, axes, prefix, split):
            target = stage / (name + ".npz")
            np.savez_compressed(target, points=xyz, labels=labels, sample_ids=np.asarray(ids), classnames=classes)
            records[name] = dict(metadata(xyz, labels, ids), split=split, axes=axes, seed_prefix=prefix,
                                 file=target.name, file_sha256=file_hash(target))

        save("test_native_xyz", native_xyz(points), test_labels, test_ids, "(x,y,z)", BASELINE_PREFIX, "test")
        resampled = sample(test_ids, RESAMPLE_PREFIX)
        if any(np.array_equal(a, b) for a, b in zip(points, resampled)):
            raise ValueError("Independent surface resampling left an entire test cloud unchanged")
        save("test_resampled", resampled, test_labels, test_ids, "(-x,z,y)", RESAMPLE_PREFIX, "test")
        save("test_resampled_native_xyz", native_xyz(resampled), test_labels, test_ids, "(x,y,z)", RESAMPLE_PREFIX, "test")
        save("calibration", sample(train_ids, BASELINE_PREFIX), train_labels, train_ids,
             "(-x,z,y)", BASELINE_PREFIX, "train")
    manifest = dict(source_url=MODELNET_URL, source_sha256=MODELNET_SHA256, numpy_version=np.__version__,
                    point_count=POINT_COUNT, calibration_per_class=per_class, calibration_seed=SPLIT_SEED,
                    calibration_selection="PCG64 without replacement within each sorted official train class",
                    sampling="Area-proportional triangle choice and uniform barycentric position; same sampler in both draws",
                    normalization="Per-cloud centroid subtraction and maximum radius, float64, then float32",
                    classes=MODELNET_CLASSES, inputs=records)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Official ModelNet10.zip")
    parser.add_argument("--baseline", type=Path, required=True, help="Prepared test.npz next to its manifest.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for controls and metadata")
    parser.add_argument("--calibration-per-class", type=int, default=20)
    args = parser.parse_args()
    if args.output.exists() or args.calibration_per_class < 1:
        parser.error("Choose a new output directory and a positive number of calibration meshes per class")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        prepare(args.source, args.baseline, stage, args.calibration_per_class)
        stage.rename(args.output)
    print(f"Saved three paired test controls and {10 * args.calibration_per_class} calibration objects to {args.output}")


if __name__ == "__main__":
    main()
