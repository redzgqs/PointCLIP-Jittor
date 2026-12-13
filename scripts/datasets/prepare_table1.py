"""Prepare the three fixed test inputs used for PointCLIP Table 1 comparisons.

Use --output for a *new* directory. It contains test.npz and manifest.json.
ModelNet10 takes Princeton's original ModelNet10.zip. ScanObjectNN takes one
of the two background-inclusive main_split test HDF5 files listed below.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np


POINT_COUNT = 1024
MODELNET_CLASSES = "bathtub bed chair desk dresser monitor night_stand sofa table toilet".split()
SCAN_CLASSES = "bag bin box cabinet chair desk display door shelf table bed pillow sink sofa toilet".split()
MODELNET_URL = "https://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip"
MODELNET_SHA256 = "9d8679435fc07d1d26f13009878db164a7aa8ea5e7ea3c8880e42794b7307d51"
SCAN_MIRROR = "https://huggingface.co/datasets/cminst/ScanObjectNN/resolve/6502fad/main_split/"
SCAN_FILES = {
    "test_objectdataset_augmentedrot_scale75.h5": (
        "PB_T50_RS", 2882, "f23822ee2f1e1d18331e91334d74adb10c8718d72d503bfa76ebe0a9348a7ea1"
    ),
    "test_objectdataset.h5": (
        "OBJ_BG", 581, "4465e207202fe9375e3c58d2e13bf44bddc1baa1fcb6b123b82f99e55353e22e"
    ),
}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit_sphere(points):
    centered = points.astype(np.float64) - np.mean(points, axis=0, dtype=np.float64)
    radius = np.linalg.norm(centered, axis=1).max()
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Object has a non-finite or zero radius")
    return (centered / radius).astype(np.float32)


def sample_off(mesh, sample_id, *, seed_prefix="pointclip-table1-v1/"):
    """Area-weighted triangle choices followed by uniform barycentric draws."""
    lines = mesh.strip().splitlines()
    if lines[0] != b"OFF":
        raise ValueError(f"Invalid OFF header in {sample_id}")
    num_vertices, num_faces, _ = map(int, lines[1].split())
    start = 2 + num_vertices
    vertices = np.fromstring(b" ".join(lines[2:start]), dtype=np.float64, sep=" ").reshape(num_vertices, 3)
    face_lines = lines[start:start + num_faces]
    if len(face_lines) != num_faces:
        raise ValueError(f"Incomplete OFF mesh: {sample_id}")
    if all(line.startswith(b"3 ") for line in face_lines):
        triangles = np.fromstring(b" ".join(face_lines), dtype=np.int64, sep=" ").reshape(num_faces, 4)[:, 1:]
    else:
        triangles = []
        for face_line in face_lines:
            count, *indices = map(int, face_line.split())
            if len(indices) != count or count < 3:
                raise ValueError(f"Invalid face in {sample_id}")
            triangles.extend((indices[0], a, b) for a, b in zip(indices[1:], indices[2:]))
        triangles = np.asarray(triangles, dtype=np.int64)
    if triangles.min() < 0 or triangles.max() >= num_vertices:
        raise ValueError(f"Face vertex out of range in {sample_id}")
    corners = vertices[triangles]
    ab = corners[:, 1] - corners[:, 0]
    ac = corners[:, 2] - corners[:, 0]
    areas = np.linalg.norm(np.cross(ab, ac), axis=1)
    if not np.all(np.isfinite(areas)) or areas.sum() <= 0:
        raise ValueError(f"No finite surface area in {sample_id}")
    seed = hashlib.sha256((seed_prefix + sample_id).encode()).digest()[:8]
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(seed, "little")))
    faces = rng.choice(len(corners), size=POINT_COUNT, p=areas / areas.sum())
    uv = rng.random((POINT_COUNT, 2))
    outside_triangle = uv.sum(axis=1) > 1
    uv[outside_triangle] = 1 - uv[outside_triangle]
    xyz = corners[faces, 0] + ab[faces] * uv[:, :1] + ac[faces] * uv[:, 1:]
    return unit_sphere(xyz[:, [0, 2, 1]] * [-1, 1, 1])


def prepare_modelnet(source):
    clouds, labels, sample_ids = [], [], []
    class_index = {name: index for index, name in enumerate(MODELNET_CLASSES)}
    with ZipFile(source) as archive:
        for member in sorted(archive.namelist()):
            match = re.fullmatch(r"ModelNet10/(\w+)/test/\1_\d+\.off", member)
            if not match:
                continue
            sample_id = member[len("ModelNet10/"):]
            clouds.append(sample_off(archive.read(member), sample_id))
            labels.append(class_index[match[1]])
            sample_ids.append(sample_id)
    metadata = {
        "dataset": "ModelNet10", "variant": "orientation-aligned OFF, official test split",
        "dataset_home": "https://modelnet.cs.princeton.edu/download.html",
        "source_url": MODELNET_URL,
        "sampling": "1024 area-proportional triangle samples, uniform within each face",
        "seed": "PCG64, little-endian uint64 from first 8 SHA256 bytes of 'pointclip-table1-v1/' + sample ID",
        "axis_mapping": "Princeton OFF (x, y, z) -> Stanford H5-compatible (-x, z, y)",
        "sample_id_definition": "Class/test/official_OFF_basename in lexicographic order",
    }
    return clouds, labels, sample_ids, MODELNET_CLASSES, metadata


def prepare_scan(source):
    import h5py

    variant, expected_rows, _ = SCAN_FILES[source.name]
    with h5py.File(source, "r") as h5:
        if h5["data"].shape != (expected_rows, 2048, 3) or h5["mask"].shape != (expected_rows, 2048):
            raise ValueError(f"Unexpected main split shape for {variant}")
        labels = h5["label"][:].reshape(-1)
        points = h5["data"][:, :POINT_COUNT, :]
    clouds = [unit_sphere(cloud) for cloud in points]
    sample_ids = [f"main_split/{source.name}#{i:04d}" for i in range(expected_rows)]
    metadata = {
        "dataset": "ScanObjectNN", "variant": variant, "split": "main_split, with background",
        "dataset_home": "https://hkust-vgd.github.io/scanobjectnn/",
        "variant_definitions": "https://github.com/hkust-vgd/scanobjectnn#h5-files",
        "source_url": SCAN_MIRROR + source.name,
        "source_distributor": "Public cminst mirror of ScanObjectNN, revision 6502fad; SHA-256 matches mirror LFS oid",
        "sampling": "First 1024 points of the 2048 stored per row; original HDF5 order; no masking or background removal",
        "axis_mapping": "Keep ScanObjectNN HDF5 XYZ, native Y-up",
        "sample_id_definition": "Zero-based HDF5 row of this variant (not a raw physical object ID)",
        "h5py_version": h5py.__version__,
    }
    return clouds, labels, sample_ids, SCAN_CLASSES, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["modelnet10", "scanobjectnn"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    if args.dataset == "modelnet10":
        expected_rows, expected_hash = 908, MODELNET_SHA256
    else:
        if args.source.name not in SCAN_FILES:
            parser.error("Use a supported main_split test HDF5 filename")
        _, expected_rows, expected_hash = SCAN_FILES[args.source.name]
    source_hash = file_hash(args.source)
    if source_hash != expected_hash:
        parser.error(f"Source SHA-256 differs from the frozen benchmark input: {source_hash}")
    prepare = prepare_modelnet if args.dataset == "modelnet10" else prepare_scan
    clouds, labels, sample_ids, classes, metadata = prepare(args.source)
    points = np.ascontiguousarray(clouds, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if (points.shape != (expected_rows, POINT_COUNT, 3)
            or labels.shape != (expected_rows,) or len(set(sample_ids)) != expected_rows
            or set(np.unique(labels)) != set(range(len(classes)))):
        raise ValueError("Incomplete test set or invalid class labels")
    metadata.update({
        "source_file": args.source.name, "source_sha256": source_hash, "numpy_version": np.__version__,
        "split": metadata.get("split", "test"), "shape": list(points.shape), "xyz_dtype": str(points.dtype),
        "normalization": "Each selected 1024-point cloud: subtract centroid, divide by maximum L2 radius in float64, cast float32",
        "inference_augmentation": "none", "classes_in_label_order": classes,
        "counts_by_class": dict(zip(classes, np.bincount(labels).tolist())),
        "points_sha256": hashlib.sha256(points.astype("<f4", copy=False).tobytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels.astype("<i8", copy=False).tobytes()).hexdigest(),
        "sample_ids_sha256": hashlib.sha256("\n".join(sample_ids).encode()).hexdigest(),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary) / "stage"
        stage.mkdir()
        output = stage / "test.npz"
        np.savez_compressed(output, points=points, labels=labels, sample_ids=np.asarray(sample_ids),
                            classnames=np.asarray(classes))
        metadata["npz_sha256"] = file_hash(output)
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        stage.rename(args.output)
    print(f"{args.output}: {metadata['variant']}, {expected_rows} samples, {len(classes)} classes")


if __name__ == "__main__":
    main()
