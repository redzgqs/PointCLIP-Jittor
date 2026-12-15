"""PointCLIP 16-shot from XYZ. Only the adapter is trainable. No visual feature cache."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock, sleep

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.fewshot.extract_features import DATA, augment, read_points, select_records
from scripts.fewshot.protocol import learning_rate, performance

SEED, EPOCHS, BATCH = 2, 250, 32
MANIFEST = ROOT / "manifests/modelnet40_16shot_seed2.json"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def gpu(query):
    return subprocess.check_output(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                    "--query-" + query, "--format=csv,noheader,nounits"], text=True).strip()


@contextmanager
def sample_memory(path):
    """Sample device memory out of process. Neither framework exposes the same allocator API."""
    with path.open("w") as log:
        proc = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                                 "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"],
                                stdout=log)
        try:
            yield
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def probe(net, out, points, labels, paired):
    # Use a throwaway forward pass. Neither optimizer nor training RNG is advanced.
    sample = points[:BATCH].copy()
    augment(sample, 1000, 0)
    visual = net.as_numpy(net.encode(sample))
    net.sync()
    if visual.shape != (BATCH, 10, 512) or not np.isfinite(visual).all():
        raise ValueError("Invalid raw RN101 features")
    np.savez(out / "probe_tmp.npz", points=sample, labels=labels[:BATCH],
             features=visual, text=net.text_raw, scale=net.scale)
    (out / "probe_tmp.npz").replace(out / "probe.npz")
    if paired:
        other = "jittor" if out.name == "pytorch" else "pytorch"
        peer = out.parent / other / "probe.npz"
        deadline = clock() + 360
        while not peer.exists():
            if clock() > deadline:
                raise TimeoutError("Missing paired probe")
            sleep(1)
        with np.load(peer, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["points"], sample)
            np.testing.assert_array_equal(ref["labels"], labels[:BATCH])
            np.testing.assert_allclose(ref["scale"], net.scale, rtol=1e-5)
            for key, data in (("features", visual), ("text", net.text_raw)):
                x, y = data.astype(np.float64), ref[key].astype(np.float64)
                cos = (x*y).sum(-1) / (np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1))
                print("probe", key, "mean/min cosine", cos.mean(), cos.min(), flush=True)
                if not (cos.mean() > .999 and cos.min() > .98):
                    raise ValueError("Encoder mismatch")
    return visual


def fit(net, out, points, labels, suffix):
    order_rng = np.random.RandomState(SEED)
    order_hash = hashlib.sha256()
    augmentation_hash = hashlib.sha256()
    with (out / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "lr", "training_loss", "training_top1_percent", "elapsed_seconds",
                         "augmentation_seed", "epoch_s", "augment_s", "encode_s", "adapter_s"])
        net.sync()
        started = clock()
        for epoch in range(1, EPOCHS + 1):
            begin = clock()
            seed = 999 + epoch
            xyz = points.copy()
            augment(xyz, seed, 0)
            aug_s = clock() - begin
            augmentation_hash.update(memoryview(xyz).cast("B"))
            lr = learning_rate(epoch, EPOCHS)
            net.start_epoch(lr)
            order = order_rng.permutation(len(points))
            order_hash.update(order.astype("<i8").tobytes())
            loss_sum, correct, encode_s, train_s = 0., 0, 0., 0.
            for idx in order.reshape(-1, BATCH):
                before = clock()
                features = net.encode(xyz[idx])
                net.sync()
                encoded = clock()
                loss, hits = net.step(features, labels[idx])
                net.sync()
                encode_s += encoded - before
                train_s += clock() - encoded
                loss_sum += loss * len(idx)
                correct += hits
                del features
            avg_loss, acc = loss_sum / len(labels), 100 * correct / len(labels)
            if not np.isfinite(avg_loss):
                raise FloatingPointError("Nonfinite loss")
            now = clock()
            writer.writerow([epoch, lr, avg_loss, acc, now-started, seed, now-begin, aug_s, encode_s, train_s])
            stream.flush()
            if epoch <= 3 or epoch % 5 == 0:
                print(f"epoch {epoch}/{EPOCHS} loss={avg_loss:.5f} train={acc:.2f}% "
                      f"time={now-started:.2f}s encode={encode_s:.2f}s", flush=True)
        net.sync()
        fit_time = clock() - started
        net.save(out / ("adapter" + suffix))
        net.sync()
        elapsed = clock() - started
    return dict(loop_seconds=fit_time, train_and_save_s=elapsed, final_loss=avg_loss,
                final_train_top1=acc, optimizer_steps=EPOCHS*len(points)//BATCH,
                epoch_batch_order_sha256=order_hash.hexdigest(), augmented_xyz_sha256=augmentation_hash.hexdigest())


def evaluate(net, out, classes, train_ids):
    test = select_records("test", classes, None)
    ids = np.array([r[0] for r in test])
    if set(train_ids).intersection(ids):
        raise ValueError("Train/test overlap")
    points = read_points(test)
    labels = np.array([r[1] for r in test], np.int32)
    # Warm both test shapes (16 and 4). No label influences training or checkpoint selection.
    for sample in (points[:16], points[-4:]):
        net.predict(net.encode(sample))
    net.sync()
    start = clock()
    scores = [net.predict(net.encode(points[i:i+16])) for i in range(0, len(points), 16)]
    net.sync()
    duration = clock() - start
    logits = np.concatenate(scores)
    if logits.shape != (2468, 40) or not np.isfinite(logits).all():
        raise ValueError("Invalid test output")
    np.savez_compressed(out / "predictions.npz", sample_ids=ids, labels=labels,
                        classnames=np.array(classes), logits=logits, predictions=logits.argmax(1))
    return dict(test_objects=len(test), test_batch=16, test_s=duration, **performance(logits, labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=["pytorch", "jittor"])
    parser.add_argument("--output", type=Path, required=True, help="New run parent directory")
    parser.add_argument("--paired", action="store_true", help="Check both probes before training")
    args = parser.parse_args()
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not uuid.startswith("GPU-") or "," in uuid:
        parser.error("Choose exactly one GPU by UUID")
    info = gpu("gpu=index,name,driver_version,memory.used,utilization.gpu").split(", ")
    if int(info[3]) > 64 or int(info[4]) > 5 or gpu("compute-apps=pid"):
        raise RuntimeError("GPU not idle: "+str(info))
    out = args.output / args.framework
    out.mkdir(parents=True, exist_ok=False)
    launch = clock()
    classes = (DATA / "shape_names.txt").read_text().splitlines()
    records = select_records("train", classes, MANIFEST)
    ids = [r[0] for r in records]
    labels = np.array([r[1] for r in records], np.int32)
    points = read_points(records)
    assert points.shape == (640, 1024, 3) and len(set(ids)) == 640
    print(args.framework, "GPU", info, "XYZ", points.shape, flush=True)
    if args.framework == "pytorch":
        from pytorch_backend import build
    else:
        from jittor_backend import build
    net = build(ROOT, classes, SEED)
    net.sync()
    assert net.params == 5513226
    setup = clock() - launch
    cfg = dict(framework=args.framework, version=net.version, seed=SEED, epochs=EPOCHS, shots=16,
               trainable_parameters=net.params, train_objects=len(ids), batch=BATCH, feature_cache=False,
               views=10, resolution=224, dtype="float32", tf32=False, setup_s=setup,
               gpu=info[1], gpu_index=info[0], gpu_uuid=uuid, driver=info[2], idle_mib=int(info[3]),
               selected_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               train_xyz_sha256=hashlib.sha256(points.tobytes()).hexdigest())
    write_json(out/"config.json", cfg)
    initial = probe(net, out, points, labels, args.paired)
    print("Starting raw XYZ training", flush=True)
    suffix = ".pt" if args.framework == "pytorch" else ".npz"
    memory = out / "memory_mib.csv"
    with sample_memory(memory):
        stats = fit(net, out, points, labels, suffix)
    samples = np.loadtxt(memory, dtype=int)
    stats.update(peak_mib=int(samples.max()), memory_samples=int(samples.size), memory_interval_ms=50)
    write_json(out/"training.json", stats)
    sample = points[:BATCH].copy()
    augment(sample, 1000, 0)
    current = net.as_numpy(net.encode(sample))
    cos = (current*initial).sum(-1)/(np.linalg.norm(current,axis=-1)*np.linalg.norm(initial,axis=-1))
    stats["frozen_check_mean_cosine"] = float(cos.mean())
    stats["frozen_check_min_cosine"] = float(cos.min())
    results = evaluate(net, out, classes, ids)
    write_json(out/"metrics.json", {**cfg, **stats, **results})
    print("Finished", stats, results, flush=True)


if __name__ == "__main__":
    main()
