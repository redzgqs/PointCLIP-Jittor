"""Measure the effect of ModelNet10 inputs and view weights on PointCLIP Table 1."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from scripts import ROOT
from scripts.datasets.prepare_table1 import MODELNET_CLASSES, file_hash

sys.path.insert(0, str(ROOT / "src"))
from pointclip_jittor.projection_settings import TABLE1


PAPER = np.array(TABLE1["modelnet10"].weights)


def verify_ids(ids, labels, names, split):
    np.testing.assert_array_equal(names, MODELNET_CLASSES)
    if labels.dtype.kind not in "iu" or not np.array_equal(np.unique(labels), np.arange(10)):
        raise ValueError("Expected all 10 classes in ModelNet10 label order")
    if labels.shape != (len(ids),) or len(set(ids)) != len(ids):
        raise ValueError("Invalid or duplicate ModelNet10 identities")
    if split == "test" and len(ids) != 908:
        raise ValueError("Expected all 908 test objects")
    for ident, label in zip(ids, labels):
        parts = ident.split("/")
        if len(parts) != 3 or parts[:2] != [names[label], split] or not parts[2].endswith(".off"):
            raise ValueError("Unexpected identity or split: " + ident)


def recombine(views, weights):
    return np.einsum("nvc,v->nc", views, weights, dtype=np.float64)


def score(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.suffix != ".npz" or args.batch_size < 1:
        raise ValueError("Choose a new NPZ destination and a positive batch size")
    with np.load(args.input, allow_pickle=False) as data:
        xyz, labels = data["points"], data["labels"]
        ids, names = data["sample_ids"].astype(str), data["classnames"].astype(str)
    verify_ids(ids, labels, names, args.split)
    if xyz.shape != (len(ids), 1024, 3) or xyz.dtype != np.float32 or not np.isfinite(xyz).all():
        raise ValueError("Invalid normalized ModelNet10 XYZ input")

    for key in ("use_mkl", "use_cutt", "use_cutlass", "use_nccl"):
        os.environ.setdefault(key, "0")
    os.environ.setdefault("conv_opt", "1")
    os.environ.setdefault("cache_name", "pointclip_projection")
    import jittor as jt
    from pointclip_jittor.models.zeroshot import ZeroShotPointCLIP

    jt.flags.use_cuda = 1
    jt.flags.use_tensorcore = 1
    with jt.no_grad():
        model = ZeroShotPointCLIP(ROOT / ("weights/clip/" + args.backbone + ".npz"), names.tolist(),
                                  ROOT / "reference/upstream/PointCLIP", "table1",
                                  dataset="modelnet10", eager_pixel_rounding=True, backbone=args.backbone)
        # ZeroShotPointCLIP normalizes each view and the entire repeated text vector.
        # Each text block already contains the factor 1/sqrt(6). Do not normalize it again.
        text_blocks = model.class_vectors.numpy().astype(np.float64).reshape(10, 6, model.feature_dim)
        native, per_view = [], []
        for start in range(0, len(ids), args.batch_size):
            batch = np.ascontiguousarray(xyz[start:start + args.batch_size])
            logits, features = model(jt.array(batch))
            native.append(logits.numpy().copy())
            per_view.append(model.scale * np.einsum("nvd,cvd->nvc", features.numpy(), text_blocks,
                                                    dtype=np.float64))
        logits, views = np.concatenate(native), np.concatenate(per_view)
        version = str(jt.__version__)
    if not np.isfinite(logits).all() or not np.isfinite(views).all():
        raise ValueError("Nonfinite features or logits")
    mixed = recombine(views, PAPER)
    # Detect missing normalization, scale, or a wrong view order. GPU and CPU reductions
    # can round differently; retain both results and report margins for near-ties.
    np.testing.assert_allclose(mixed, logits, rtol=0.003, atol=0.1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp)/"scores.npz"
        np.savez_compressed(staged, sample_ids=ids, labels=labels, classnames=names, split=args.split,
                            view_scores=views, native_logits=logits, paper_weights=PAPER,
                            input_file_sha256=file_hash(args.input), jittor_version=version, backbone=args.backbone)
        os.link(staged, args.output)
    print("{}: {} objects, native/recombined max logit difference {:.6g}".format(
        args.output, len(ids), np.max(np.abs(mixed-logits))), flush=True)


def load_scores(path, split):
    with np.load(path, allow_pickle=False) as data:
        if data["split"].item() != split:
            raise ValueError("Unexpected split in " + str(path))
        record = {k: data[k] for k in ("labels", "sample_ids", "classnames", "view_scores", "native_logits")}
        np.testing.assert_array_equal(data["paper_weights"], PAPER)
        record["input_sha256"] = str(data["input_file_sha256"].item())
        record["backbone"] = str(data["backbone"].item())
    verify_ids(record["sample_ids"], record["labels"], record["classnames"], split)
    count = len(record["labels"])
    for key, shape in (("view_scores", (count, 6, 10)), ("native_logits", (count, 10))):
        if record[key].shape != shape or not np.isfinite(record[key]).all():
            raise ValueError("Invalid {} in {}".format(key, path))
    return record


def search_grid(record):
    # Checkpoint RN50 YAML sets TIME=4 and RANGE=1. Python product matches the
    # authors' a..f loop order and strict improvement keeps the first optimum.
    candidates = np.asarray(list(itertools.product((.25, .5, .75, 1.), repeat=6)))
    counts = np.empty(len(candidates), dtype=np.int32)
    for start in range(0, len(candidates), 32):
        block = candidates[start:start+32]
        logits = np.einsum("kv,nvc->knc", block, record["view_scores"])
        counts[start:start+len(block)] = (logits.argmax(2) == record["labels"]).sum(1)
    idx = int(counts.argmax())
    return candidates[idx], int(counts[idx]), int((counts == counts[idx]).sum())


def classification(logits, labels):
    order = np.argsort(-logits, axis=1, kind="stable")
    pred = order[:, 0]
    correct = int((pred == labels).sum())
    return pred, dict(correct=correct, objects=len(pred), top1_percent=100*correct/len(pred),
                      top5_correct=int((order[:, :5] == labels[:, None]).any(1).sum()))


def paired(reference, predictions, labels):
    return dict(changed_predictions=int((reference != predictions).sum()),
                gained=int(((reference != labels) & (predictions == labels)).sum()),
                lost=int(((reference == labels) & (predictions != labels)).sum()))


def verify_transfer(calibration, test):
    if test["backbone"] != calibration["backbone"]:
        raise ValueError("Evaluate each backbone with its own calibration and test scores")
    np.testing.assert_array_equal(test["classnames"], calibration["classnames"])
    train_ids = {ident.split("/")[-1] for ident in calibration["sample_ids"]}
    if train_ids.intersection(ident.split("/")[-1] for ident in test["sample_ids"]):
        raise ValueError("Calibration and evaluation have overlapping mesh identities")


def evaluate(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    calibration = load_scores(args.calibration, "train")
    train_ids = {ident.split("/")[-1] for ident in calibration["sample_ids"]}
    weights, correct, ties = search_grid(calibration)
    report = {"backbone": calibration["backbone"],
              "calibration": dict(objects=len(train_ids), correct=correct, weights=weights.tolist(),
                                  candidates=4096, optimal_candidates=ties,
                                  tie_break="first lexicographic tuple in the official grid",
                                  input_sha256=calibration["input_sha256"]),
              "paper_weights": PAPER.tolist(), "tests": {}}
    train_labels = calibration["labels"]
    for name, choice in (("paper", PAPER), ("uniform", np.ones(6))):
        _, metrics = classification(recombine(calibration["view_scores"], choice), train_labels)
        report["calibration"][name + "_correct"] = metrics["correct"]

    exports, baseline = [], None
    for arg in args.test:
        name, sep, path = arg.partition("=")
        if not sep or not name.isidentifier() or name in report["tests"]:
            raise ValueError("Each test must be a unique name=path")
        data = load_scores(path, "test")
        verify_transfer(calibration, data)
        ids, labels, views = data["sample_ids"], data["labels"], data["view_scores"]
        if baseline is None:
            if name != "baseline":
                raise ValueError("Use baseline=PATH for the first test input")
            baseline = data
        np.testing.assert_array_equal(ids, baseline["sample_ids"])
        np.testing.assert_array_equal(labels, baseline["labels"])
        native = data["native_logits"]
        mixed = recombine(views, PAPER)
        errors = np.abs(mixed-native)
        sorted_native = np.sort(native.astype(np.float64), axis=1)
        gap = sorted_native[:, -1] - sorted_native[:, -2]
        rows = {"input_sha256": data["input_sha256"],
                "decomposition": dict(max_abs=float(errors.max()), mean_abs=float(errors.mean()),
                                      changed_top1=int((native.argmax(1) != mixed.argmax(1)).sum()),
                                      near_ties=int((gap <= 2*errors.max(1)).sum())), "policies": {}}
        predictions = {}
        for policy, logits in (("paper", native), ("paper_recombined", mixed),
                               ("uniform", recombine(views, np.ones(6))),
                               ("train_calibrated", recombine(views, weights))):
            pred, metrics = classification(logits, labels)
            metrics["vs_baseline_paper"] = paired(baseline["native_logits"].argmax(1), pred, labels)
            metrics["vs_same_input_paper"] = paired(native.argmax(1), pred, labels)
            rows["policies"][policy] = metrics
            predictions[policy] = pred
        exports.extend(zip(itertools.repeat(name), ids, labels, *predictions.values()))
        report["tests"][name] = rows

    # Diagnostic only, after all primary predictions have been fixed. It gives the
    # best attainable top-1 within the authors' finite grid on these specific scores.
    _, oracle_correct, oracle_ties = search_grid(baseline)
    report["baseline_test_label_oracle_only"] = dict(objects=len(baseline["labels"]), correct=oracle_correct,
                                                     candidates=4096, optimal_candidates=oracle_ties)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp)/"report"
        staged.mkdir()
        (staged/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        with (staged/"predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("variant", "sample_id", "label", "paper", "paper_recombined",
                             "uniform", "train_calibrated"))
            writer.writerows(exports)
        staged.rename(args.output)
    print(json.dumps(report, indent=2))


def integer_grid_counts(record, levels=10):
    """Count correct objects at every integer tuple in lexicographic order."""
    views = np.asarray(record["view_scores"], dtype=np.float64)
    labels = record["labels"]
    rows = np.arange(len(labels))
    triples = np.array(list(itertools.product(range(1, levels + 1), repeat=3)))
    counts = np.empty((len(triples), len(triples)), dtype=np.int32)

    # For a fixed first three weights, bound true-class minus competitor scores over
    # all last three weights. Count guaranteed wins once and skip guaranteed losses.
    # Near ties fall through to the same six-term float64 calculation as recombine().
    margins = views[rows, :, labels][:, :, None] - views
    remaining = margins[:, 3:, :]
    lower = np.minimum(remaining, levels * remaining).sum(axis=1)
    upper = np.maximum(remaining, levels * remaining).sum(axis=1)
    magnitude = levels * np.abs(views).sum(axis=1)
    guard = 64 * np.finfo(np.float64).eps * (magnitude + magnitude[rows, labels, None])
    for i, prefix in enumerate(triples):
        fixed = np.einsum("nvc,v->nc", margins[:, :3, :], prefix)
        fixed[rows, labels] = np.inf  # Only the other nine classes constrain a correct prediction.
        wins = np.all(fixed + lower > guard, axis=1)
        losses = np.any(fixed + upper < -guard, axis=1)
        unresolved = ~(wins | losses)
        counts[i].fill(np.count_nonzero(wins))
        if not unresolved.any():
            continue
        active_views, targets = views[unresolved], labels[unresolved]
        for start in range(0, len(triples), 64):
            suffix = triples[start:start + 64]
            block = np.empty((len(suffix), 6), dtype=np.float64)
            block[:, :3], block[:, 3:] = prefix, suffix
            logits = np.einsum("kv,nvc->knc", block, active_views)
            counts[i, start:start + len(block)] += (logits.argmax(axis=2) == targets).sum(axis=1)
    return counts.reshape(-1)


def integer_winner(record):
    counts = integer_grid_counts(record)
    winning_index = int(counts.argmax())
    weights = np.array(np.unravel_index(winning_index, (10,) * 6)) + 1
    best = int(counts[winning_index])
    direct = recombine(record["view_scores"], weights)
    if int((direct.argmax(axis=1) == record["labels"]).sum()) != best:
        raise ValueError("Direct six-view recombination disagrees with the winning count")
    paper_index = np.ravel_multi_index(tuple(PAPER - 1), (10,) * 6)
    paper = recombine(record["view_scores"], PAPER)
    if int((paper.argmax(axis=1) == record["labels"]).sum()) != counts[paper_index]:
        raise ValueError("Paper weights disagree with their entry in the integer grid")
    return weights, dict(weights=weights.tolist(), correct=best, objects=len(direct),
                         optimal_tuples=int(np.count_nonzero(counts == best)),
                         direct_recombination_correct=best)


def dense_grid(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    calibration = load_scores(args.calibration, "train")
    test = load_scores(args.test, "test")
    verify_transfer(calibration, test)
    weights, fit = integer_winner(calibration)
    predictions, independent = classification(recombine(test["view_scores"], weights), test["labels"])
    paper_pred, paper = classification(test["native_logits"], test["labels"])
    independent["weights"] = weights.tolist()
    independent["vs_native_paper"] = paired(paper_pred, predictions, test["labels"])
    _, oracle = integer_winner(test)
    inputs = {}
    for name, path, data in (("calibration", args.calibration, calibration), ("test", args.test, test)):
        mixed = recombine(data["view_scores"], PAPER)
        native = data["native_logits"]
        inputs[name] = dict(objects=len(data["labels"]), score_npz_sha256=file_hash(path),
                            input_npz_sha256=data["input_sha256"],
                            native_paper_correct=int((native.argmax(1) == data["labels"]).sum()),
                            recombined_paper_correct=int((mixed.argmax(1) == data["labels"]).sum()),
                            native_recombined_matching_top1=int((mixed.argmax(1) == native.argmax(1)).sum()),
                            native_recombined_max_abs=float(np.abs(mixed-native).max()))
    result = dict(backbone=test["backbone"], candidates=10 ** 6, levels=list(range(1, 11)),
                  protocol="Exhaustive sensitivity analysis over the integer range reported in Table 1. "
                           "The paper does not specify an exhaustive million-tuple search.",
                  tie_break="First lexicographic top-1 optimum; counts include all tied tuples, including proportional ones. "
                            "Equal class scores use the first class in the stored order.",
                  score_check="Float64 weighted recombination of frozen Jittor per-view scores; native GPU logits "
                              "in the input caches correspond to the paper weights.",
                  inputs=inputs, paper_weights=PAPER.tolist(), native_paper_test=paper, train_selection=fit,
                  test_with_frozen_train_weights=independent, test_label_oracle_only=oracle)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "report.json"
        staged.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.link(staged, args.output)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    scoring = subs.add_parser("score", help="Cache frozen per-view class scores with Jittor CLIP")
    scoring.add_argument("--input", type=Path, required=True)
    scoring.add_argument("--split", choices=("train", "test"), required=True)
    scoring.add_argument("--batch-size", type=int, default=8)
    scoring.add_argument("--backbone", choices=("RN50", "RN101"), default="RN50")
    scoring.add_argument("--output", type=Path, required=True)
    evaluation = subs.add_parser("evaluate", help="Fit grid weights on train and compare paired test scores")
    evaluation.add_argument("--calibration", type=Path, required=True)
    evaluation.add_argument("--test", nargs="+", required=True, help="baseline=PATH followed by name=PATH controls")
    evaluation.add_argument("--output", type=Path, required=True)
    dense = subs.add_parser("dense-grid", help="Measure sensitivity across all 1..10 integer view weights")
    dense.add_argument("--calibration", type=Path, required=True, help="Jittor train-split score cache")
    dense.add_argument("--test", type=Path, required=True, help="Jittor baseline test score cache")
    dense.add_argument("--output", type=Path, required=True, help="new report JSON file")
    args = parser.parse_args()
    if args.command == "score":
        score(args)
    elif args.command == "evaluate":
        evaluate(args)
    else:
        dense_grid(args)


if __name__ == "__main__":
    main()
