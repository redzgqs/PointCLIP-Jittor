"""Audit two Table 1 runs against the prepared test set, before and after full evaluation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


PAPER = {
    "modelnet10": (30.23, 100, 1.7, (2, 5, 7, 10, 5, 6), 10),
    "scanobjectnn": (15.38, 196, 1.8, (3, 10, 7, 4, 1, 0), 15),
}

V1_TABLE1 = "PointCLIP, CVPR 2022, Table 1"
V2_TABLE2 = "PointCLIP V2, ICCV 2023, Table 2, PointCLIP [62] row"
FEATURE_DIMS = {"RN50": 1024, "RN101": 512}


def check(value, message):
    if not value:
        raise ValueError(message)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ranked_scores(run, truth, total_classes):
    scores = run["logits"].astype(np.float32)
    check(scores.shape == (len(truth), total_classes) and np.isfinite(scores).all(), "Invalid score matrix")
    order = np.argsort(-scores, axis=1, kind="stable")
    np.testing.assert_array_equal(order[:, 0], run["predictions"].ravel())
    return scores, order[:, 0], (order[:, :5] == truth[:, None]).any(axis=1)


def cosines(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    check(np.isfinite(denom).all() and np.all(denom > 0), "Invalid features in cosine comparison")
    return np.clip(np.sum(a * b, axis=-1) / denom, -1.0, 1.0)


def compare_depth(jt, pt, points, ids, resolution, feature_dim):
    for run in (jt, pt):
        np.testing.assert_array_equal(run["points"], points)
    a, b = jt["depth"], pt["depth"]
    shape = (len(points), 6, resolution, resolution)
    check(a.shape == b.shape == shape, "Invalid audit depth shape")
    check(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite depth")
    check((a >= 0).all() and (b >= 0).all(), "Negative rendered depth")
    rows = []
    for i, sample in enumerate(ids):
        for v in range(6):
            av, bv = a[i, v], b[i, v]
            occupied_a, occupied_b = av > 0, bv > 0
            common = occupied_a & occupied_b
            union = occupied_a | occupied_b
            check(common.any(), "Empty view for " + str(sample))
            delta = np.abs(av.astype(np.float64) - bv.astype(np.float64))
            rows.append(dict(sample_id=str(sample), view=v + 1, jittor_occupied=int(occupied_a.sum()),
                             pytorch_occupied=int(occupied_b.sum()), mask_xor_pixels=int((occupied_a ^ occupied_b).sum()),
                             mask_iou=float(common.sum()/union.sum()), max_abs_depth=float(delta.max()),
                             max_abs_depth_shared_pixels=float(delta[common].max())))
    x, y = jt["view_features"], pt["view_features"]
    check(x.shape == y.shape == (len(ids), 6, feature_dim), "Incorrect visual feature shape")
    xt, yt = jt["text_features"], pt["text_features"]
    check(xt.shape == yt.shape == (len(jt["classnames"]), feature_dim), "Incorrect text feature shape")
    report = dict(views_audited=len(rows), mask_xor_pixels=sum(r["mask_xor_pixels"] for r in rows),
                  min_mask_iou=min(r["mask_iou"] for r in rows), max_abs_depth=max(r["max_abs_depth"] for r in rows),
                  max_abs_depth_shared_pixels=max(r["max_abs_depth_shared_pixels"] for r in rows),
                  min_visual_cosine=float(cosines(x, y).min()), min_text_cosine=float(cosines(xt, yt).min()))
    # Proceed automatically only for identical foreground masks and float32-scale differences.
    report["depth_agreement"] = bool(report["mask_xor_pixels"] == 0 and
                                     np.allclose(a, b, rtol=1e-5, atol=1e-6))
    report["depth_rtol"], report["depth_atol"] = 1e-5, 1e-6
    return rows, report


def compare(args):
    with np.load(args.prepared, allow_pickle=False) as source, np.load(args.jittor, allow_pickle=False) as jt, \
            np.load(args.pytorch, allow_pickle=False) as pt:
        for key in ("dataset", "protocol", "resolution", "camera_distance", "view_weights", "sample_rows",
                    "sample_ids", "labels", "classnames", "tokens", "prompts", "input_sha256", "input_file_sha256"):
            np.testing.assert_array_equal(jt[key], pt[key], err_msg=key)
        # Early RN50 archives omitted the backbone. Other backbones always record it.
        backbone, reference = (str(run["backbone"].item()) if "backbone" in run else "RN50"
                               for run in (jt, pt))
        check(backbone == reference and backbone in FEATURE_DIMS, "Mismatched or unsupported CLIP backbones")
        name = str(jt["dataset"].item())
        published, resolution, distance, weights, nclasses = PAPER[name]
        source_hash = file_hash(args.prepared)
        source_title, variant = V1_TABLE1, "ModelNet10"
        check(str(jt["framework"].item()).lower() == "jittor" and str(pt["framework"].item()).lower() == "pytorch",
              "Incorrect frameworks or swapped output files")
        check(str(jt["input_file_sha256"].item()) == source_hash, "Source file hash mismatch")
        check(str(jt["protocol"].item()) == "table1" and int(jt["resolution"]) == resolution, "Wrong table protocol")
        np.testing.assert_allclose(jt["camera_distance"], distance)
        np.testing.assert_array_equal(jt["view_weights"], weights)
        idx = jt["sample_rows"]
        classes = source["classnames"]
        full_ids = source["sample_ids"].astype(str)
        check(len(full_ids) == len(set(full_ids)), "Duplicate source ID")
        check(len(idx) and idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer) and len(idx) == len(set(idx)),
              "Missing or duplicate selection rows")
        check(idx.min() >= 0 and idx.max() < len(full_ids), "Selected row out of bounds")
        if name == "modelnet10":
            check(len(full_ids) == 908, "ModelNet10 requires exactly 908 test objects")
        else:
            manifest = json.loads(args.prepared.with_name("manifest.json").read_text(encoding="utf-8"))
            check(manifest["npz_sha256"] == source_hash and manifest["dataset"] == "ScanObjectNN",
                  "ScanObjectNN manifest does not describe the supplied NPZ")
            variant = manifest["variant"]
            expected_split = {"PB_T50_RS": ("test_objectdataset_augmentedrot_scale75.h5", 2882),
                              "OBJ_BG": ("test_objectdataset.h5", 581)}
            source_name, required_count = expected_split[variant]
            check(manifest["source_file"] == source_name and len(full_ids) == required_count,
                  "Incorrect ScanObjectNN file or incomplete split")
            if variant == "OBJ_BG":
                published, source_title = 19.28, V2_TABLE2
        if not args.audit:
            np.testing.assert_array_equal(idx, np.arange(len(full_ids)))
        labels = source["labels"].ravel()[idx]
        check(len(set(classes)) == len(classes) == nclasses and jt["tokens"].shape == (nclasses, 77),
              "Class vocabulary or token shape differs from expected")
        if not args.audit:
            check(len(set(labels.tolist())) == nclasses, "The full test split is missing classes")
        check(labels.min() >= 0 and labels.max() < nclasses, "Label out of bounds")
        ids = full_ids[idx]
        np.testing.assert_array_equal(jt["classnames"], classes)
        np.testing.assert_array_equal(jt["sample_ids"], ids)
        np.testing.assert_array_equal(jt["labels"].ravel(), labels)
        points = np.ascontiguousarray(source["points"][idx], dtype="<f4")
        check(points.shape == (len(ids), 1024, 3) and np.isfinite(points).all(), "Invalid prepared XYZ")
        xyz_hash = hashlib.sha256(points.tobytes()).hexdigest()
        check(xyz_hash == str(jt["input_sha256"].item()), "Evaluated input differs from prepared input")
        jlog, jpred, jtop5 = ranked_scores(jt, labels, nclasses)
        plog, ppred, ptop5 = ranked_scores(pt, labels, nclasses)
        n = len(labels)
        jhit, phit, same = jpred == labels, ppred == labels, jpred == ppred
        summary = dict(dataset=name, backbone=backbone, stage="audit" if args.audit else "full",
                       objects=n, classnames=list(map(str, classes)),
                       samples_per_class=np.bincount(labels, minlength=nclasses).tolist(),
                       resolution=resolution, camera_distance=distance, view_weights=list(weights),
                       input_sha256=xyz_hash, input_file_sha256=source_hash, variant=variant,
                       paper_reference_percent=published, paper_reference_source=source_title,
                       jittor_correct=int(jhit.sum()), pytorch_correct=int(phit.sum()),
                       jittor_top1_percent=100*float(jhit.mean()), pytorch_top1_percent=100*float(phit.mean()),
                       jittor_minus_paper_pp=100*float(jhit.mean()) - published,
                       pytorch_minus_paper_pp=100*float(phit.mean()) - published,
                       jittor_top5_correct=int(jtop5.sum()), pytorch_top5_correct=int(ptop5.sum()),
                       jittor_top5_percent=100*float(jtop5.mean()), pytorch_top5_percent=100*float(ptop5.mean()),
                       same_top1=int(same.sum()), agreement_percent=100*float(same.mean()),
                       score_cosine_mean=float(cosines(jlog, plog).mean()))
        if args.audit:
            view_rows, summary["projection"] = compare_depth(jt, pt, points, ids, resolution, FEATURE_DIMS[backbone])
    args.output.mkdir(parents=True, exist_ok=False)
    samples = [dict(sample_id=str(ids[i]), label=str(classes[labels[i]]), jittor=str(classes[jpred[i]]),
                    pytorch=str(classes[ppred[i]]), jittor_in_top5=bool(jtop5[i]), pytorch_in_top5=bool(ptop5[i]))
               for i in range(n)]
    write_csv(args.output / "aligned_predictions.csv", samples)
    class_rows = []
    for index, label in enumerate(classes):
        mask = labels == index
        class_rows.append(dict(label=str(label), total=int(mask.sum()), jittor_correct=int((mask & jhit).sum()),
                               pytorch_correct=int((mask & phit).sum()), same_top1=int((mask & same).sum())))
    write_csv(args.output / "per_class.csv", class_rows)
    if args.audit:
        write_csv(args.output / "projection_per_view.csv", view_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)
    if args.audit and not summary["projection"]["depth_agreement"]:
        raise ValueError("Inspect saved mismatched masks / depths before running full evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "jittor", "pytorch", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--audit", action="store_true", help="expect raw XYZ, six rendered views and encoder features")
    compare(parser.parse_args())
