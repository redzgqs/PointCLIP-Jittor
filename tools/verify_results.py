"""Verify published scores from the repository CSVs. No GPU or third-party packages required."""
import csv
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
SHOTS = (1, 2, 4, 8, 16)
# Test set size and number of classes for each evaluation split.
SPLITS = {
    "ModelNet10": (908, 10),
    "ModelNet40": (2468, 40),
    "ScanObjectNN PB_T50_RS": (2882, 15),
    "ScanObjectNN OBJ_BG": (581, 15),
}


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(valid, context):
    if not valid:
        raise ValueError(context)


def check_value(actual, expected, context, tolerance=1e-8):
    check(isclose(actual, float(expected), abs_tol=tolerance, rel_tol=0),
          f"{context}: measured {actual}, recorded {expected}")


def verify_rankings(zero_shot):
    if zero_shot:
        summary_file, rankings_file = "zero_table1.csv", "zero_predictions.csv"
        group, key, suffix = "dataset", "dataset", "_percent"
        sizes = SPLITS
    else:
        summary_file, rankings_file = "shot_comparison.csv", "predictions.csv"
        group, key, suffix = "shot", "shots", ""
        sizes = {str(k): SPLITS["ModelNet40"] for k in SHOTS}

    records = read_rows(summary_file)
    summary = {row[key]: row for row in records}
    predictions = defaultdict(list)
    for row in read_rows(rankings_file):
        predictions[row[group]].append(row)
    check(len(records) == len(summary) and summary.keys() == predictions.keys() == sizes.keys(),
          f"Missing, unexpected or duplicate experiments in {summary_file} or {rankings_file}")

    index = {}
    for label, (count, num_classes) in sizes.items():
        name = label if zero_shot else f"{label}-shot"
        rows, expected = predictions[label], summary[label]
        truth = {r["sample_id"]: r["truth"] for r in rows}
        check(len(rows) == len(truth) == count and "" not in truth, f"{name}: invalid test IDs")
        check_value(count, expected["test_rows" if zero_shot else "test_objects"], name)
        if not zero_shot:
            check_value(int(label) * 40, expected["train_objects"], f"{name} support size")
        dataset = label if zero_shot else "ModelNet40"
        check(index.setdefault(dataset, truth) == truth, f"{name}: test IDs or labels changed")
        classes = set(truth.values())
        check(len(classes) == num_classes and "" not in classes,
              f"{name}: incomplete label set")
        hits = []
        for framework in ("jittor", "pytorch"):
            first = five = 0
            for row in rows:
                ranks = [row[f"{framework}_rank{i}"] for i in range(1, 6)]
                check(len(set(ranks)) == 5 and classes.issuperset(ranks),
                      f"{name}: invalid {framework} ranks for {row['sample_id']}")
                first += ranks[0] == row["truth"]
                five += row["truth"] in ranks
            check_value(first, expected[f"{framework}_correct"], f"{name} {framework} hits")
            for rank, correct in ((1, first), (5, five)):
                check_value(100 * correct / count, expected[f"{framework}_top{rank}{suffix}"],
                            f"{name} {framework} top-{rank}")
            hits.append(first)
        same = sum(r["jittor_rank1"] == r["pytorch_rank1"] for r in rows)
        check_value(same, expected["same_top1"], f"{name} matching predictions")
        check_value(100 * same / count, expected["agreement_percent"], f"{name} agreement")
        print(f"{name:24} {count:6} {hits[0]:7} {hits[1]:8} {same:7}")
    return index, summary


def verify_training(summary):
    losses = read_rows("loss_16shot.csv")
    check(len(losses) == 250, "Expected 250 epochs")
    gaps = []
    for epoch, row in enumerate(losses, start=1):
        check(int(row["epoch"]) == epoch and int(row["augmentation_seed"]) == 999 + epoch,
              f"Wrong epoch or augmentation seed at epoch {epoch}")
        gap = float(row["pytorch_loss"]) - float(row["jittor_loss"])
        check(isfinite(gap), f"Non-finite loss at epoch {epoch}")
        check_value(gap, row["delta_loss"], f"Loss difference at epoch {epoch}")
        gaps.append(abs(gap))
    for framework in ("jittor", "pytorch"):
        check_value(float(losses[-1][f"{framework}_loss"]), summary[f"{framework}_final_loss"], framework)
    check_value(sum(gaps) / len(gaps), summary["mean_abs_epoch_loss_gap"], "Mean absolute loss gap")
    check_value(max(gaps), summary["max_abs_epoch_loss_gap"], "Maximum absolute loss gap")


def verify_controls():
    # These two files summarize a later paired run. Its baseline differs from the first Table 1 run.
    controls = read_rows("modelnet10_controls.csv")
    fixed = {}
    for row in controls:
        check(int(row["objects"]) == 908, "Incomplete ModelNet10 control")
        check_value(100 * int(row["correct"]) / 908, row["top1_percent"], row["policy"], 0.000051)
        uses_test_labels = row["policy"].startswith("test_label_oracle")
        check(row["test_labels_used_to_choose_weights"] == str(uses_test_labels), row["policy"])
        if row["policy"] == "paper":
            fixed[row["backbone"], row["input"]] = int(row["correct"])
    pairs = read_rows("modelnet10_frameworks.csv")
    check(len(fixed) == 12 and len(pairs) == 4, "Missing ModelNet10 control rows")
    for row in pairs:
        name = (row["backbone"], row["input"])
        both = int(row["both_correct"])
        check(int(row["objects"]) == 908 and fixed[name] == int(row["jittor_correct"]), name)
        total = both + int(row["both_wrong"])
        for framework in ("jittor", "pytorch"):
            only = int(row[f"{framework}_only_correct"])
            total += only
            check_value(both + only, row[f"{framework}_correct"], name)
            check_value(100 * (both + only) / 908, row[f"{framework}_top1_percent"], name, 0.000051)
        check(total == 908, name)
        check_value(100 * int(row["matching_predictions"]) / 908, row["agreement_percent"], name, 0.000051)


def main():
    print(f"{'split':24}   rows  Jittor  PyTorch   agree")
    zero, _ = verify_rankings(zero_shot=True)
    few, summary = verify_rankings(zero_shot=False)
    check(zero["ModelNet40"] == few["ModelNet40"], "Different ModelNet40 test sets")
    verify_training(summary["16"])
    verify_controls()
    print("Verified top-1, top-5, prediction agreement, 16-shot losses and ModelNet10 control summaries.")


if __name__ == "__main__":
    main()
