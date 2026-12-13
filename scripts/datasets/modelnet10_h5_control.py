"""Prepare an ID-matched Stanford HDF5 control for the ModelNet10 Table 1 experiment."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np

from scripts.datasets.prepare_table1 import POINT_COUNT, file_hash, unit_sphere
from scripts.modelnet40 import DATA, dataset_index
from scripts.zeroshot.table1 import read_test_set


def read_matched_points(directory, ids, labels, classes):
    import h5py

    stanford_classes = (directory / "shape_names.txt").read_text().splitlines()
    records = dataset_index("test", stanford_classes, directory)
    if len(records) != 2468 or len(set(stanford_classes)) != 40:
        raise ValueError("Expected the full Stanford ModelNet40 test split")
    by_id = {name: (stanford_classes[label], shard, row) for name, label, shard, row in records}
    shards = sorted({shard for _, _, shard, _ in records})
    normalized = np.empty((len(ids), POINT_COUNT, 3), dtype=np.float32)
    native = np.empty_like(normalized)
    centers = np.empty((len(ids), 3), dtype=np.float64)
    radii = np.empty(len(ids), dtype=np.float64)
    with ExitStack() as stack:
        arrays = {path: stack.enter_context(h5py.File(path, "r"))["data"] for path in shards}
        for i, sample_id in enumerate(ids):
            path = PurePosixPath(str(sample_id))
            category = str(classes[labels[i]])
            if path.parts[:-1] != (category, "test") or path.suffix != ".off":
                raise ValueError("Unexpected ModelNet10 OFF test ID: " + str(path))
            key = str(PurePosixPath(category) / path.with_suffix(".ply").name)
            if key not in by_id or by_id[key][0] != category:
                raise ValueError("Missing or mislabeled Stanford test object: " + key)
            _, shard, row = by_id[key]
            stored = arrays[shard][row, :POINT_COUNT, :3]
            if (stored.shape != (POINT_COUNT, 3) or stored.dtype != np.float32
                    or not np.isfinite(stored).all()):
                raise ValueError("Invalid Stanford XYZ: " + key)
            native[i] = stored
            raw = stored.astype(np.float64)
            centers[i] = raw.mean(axis=0)
            radii[i] = np.linalg.norm(raw - centers[i], axis=1).max()
            normalized[i] = unit_sphere(raw)
    source_stats = {
        "shard_sha256": {path.name: file_hash(path) for path in shards},
        "centroid_min_by_axis": centers.min(axis=0).tolist(),
        "centroid_max_by_axis": centers.max(axis=0).tolist(),
        "centroid_norm_max": float(np.linalg.norm(centers, axis=1).max()),
        "centered_max_radius_range": [float(radii.min()), float(radii.max())],
    }
    return normalized, native, source_stats


def symmetric_distance(first, first_tree, second, second_tree):
    """Average the two directed mean nearest-neighbor Euclidean distances."""
    forward = second_tree.query(first, k=1)[0].mean()
    reverse = first_tree.query(second, k=1)[0].mean()
    return float((forward + reverse) / 2)


def geometry_evidence(off, h5, ids, labels, classes):
    from scipy.spatial import cKDTree

    rows = []
    groups = {}
    for label, name in enumerate(classes):
        group = sorted(np.flatnonzero(labels == label), key=lambda i: ids[i])
        if len(group) < 2:
            raise ValueError("Within-class comparison needs at least two objects: " + str(name))
        trees = {i: cKDTree(h5[i]) for i in group}
        matched, mismatched = [], []
        for i, other in zip(group, group[1:] + group[:1]):
            off_tree = cKDTree(off[i])
            pair = symmetric_distance(off[i], off_tree, h5[i], trees[i])
            control = symmetric_distance(off[i], off_tree, h5[other], trees[other])
            matched.append(pair)
            mismatched.append(control)
            rows.append({"id": str(ids[i]), "control_id": str(ids[other]),
                         "matched_distance": pair, "control_distance": control})
        better = int(np.count_nonzero(np.array(matched) < mismatched))
        groups[str(name)] = {"objects": len(group), "matched_closer": better,
                             "matched_median": float(np.median(matched)), "control_median": float(np.median(mismatched))}
    exceptions = [r["id"] for r in rows if r["matched_distance"] >= r["control_distance"]]
    return {
        "method": "Symmetric mean nearest-neighbor Euclidean distance in unit-sphere coordinates, unsquared. "
                  "For each OFF compare the same-ID H5 to the next ID (cyclic lexicographic order) in that class. "
                  "No extra rotation, registration or shape fitting. Smaller means closer.",
        "objects": len(rows), "matched_closer": len(rows) - len(exceptions),
        "matched_closer_fraction": (len(rows) - len(exceptions)) / len(rows),
        "matched_median": float(np.median([r["matched_distance"] for r in rows])),
        "control_median": float(np.median([r["control_distance"] for r in rows])),
        "matched_not_closer_ids": exceptions, "by_class": groups, "pairs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="the prepared Princeton OFF test.npz")
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    parser.add_argument("--h5-root", type=Path, default=DATA, help="the Stanford ModelNet40 HDF5 directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    off, labels, ids, classes = read_test_set(args.baseline, "modelnet10")
    clouds, native, stats = read_matched_points(args.h5_root, ids, labels, classes)
    evidence = geometry_evidence(off, clouds, ids, labels, classes)
    manifest = {
        "dataset": "ModelNet10 official test IDs matched to Stanford ModelNet40 HDF5",
        "sampling": "First 1024 stored HDF5 XYZ, native axes; subtract their centroid and divide by their "
                    "maximum L2 radius using the same unit_sphere function as the Princeton OFF baseline.",
        "baseline_sha256": file_hash(args.baseline), "h5_before_unit_sphere": stats,
        "geometry_comparison": evidence, "classes_in_label_order": classes.tolist(),
        "counts_by_class": dict(zip(classes.tolist(), np.bincount(labels).tolist())),
        "points_sha256": hashlib.sha256(clouds.astype("<f4", copy=False).tobytes()).hexdigest(),
        "sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "native_control": {
            "file": "test_h5_native.npz",
            "sampling": "Same rows, labels, class order and first 1024 XYZ as test_h5.npz; "
                        "keep the original Stanford HDF5 float32 coordinates without further normalization.",
            "points_sha256": hashlib.sha256(native.astype("<f4", copy=False).tobytes()).hexdigest(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(args.output.parent)) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        path = stage / "test_h5.npz"
        np.savez_compressed(path, points=clouds, labels=labels, sample_ids=ids, classnames=classes)
        manifest["npz_sha256"] = file_hash(path)
        native_path = stage / manifest["native_control"]["file"]
        np.savez_compressed(native_path, points=native, labels=labels, sample_ids=ids, classnames=classes)
        manifest["native_control"]["npz_sha256"] = file_hash(native_path)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print("Prepared {} shapes; same-ID HDF5 shape closer than class control for {}/{}.".format(
        len(ids), evidence["matched_closer"], evidence["objects"]))


if __name__ == "__main__":
    main()
