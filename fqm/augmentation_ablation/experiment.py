"""Compare four JPEG/resize augmentations with a fixed native-image scorer."""
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "transfer56_20261205"
R73 = HERE.parent / "transfer73_20261205"
P = HERE / "protocol"
ARMS = ("A0", "A1", "A2", "A3")
METHODS = {
    "A0": "original pixels",
    "A1": "JPEG 4:2:0 at 512, quality 71–81",
    "A2": "Lanczos 512 → sampled side → 512",
    "A3": "Lanczos 512 → sampled side → JPEG 4:2:0 quality 71–81 → Lanczos 512",
}

def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(BASE))
runner = load_script("base56", BASE / "experiment.py")
core = runner.core
CAL_PROFILES = (*runner.PROFILES, "codec_bridge")


class PairedTraining(runner.PairedTraining):
    def __getitem__(self, index):
        seed = core.seed_int("train-processing-v2", runner.CONFIG["seed"], self.epoch, index)
        rng = np.random.default_rng(seed)
        # Preserve the successful chain's quality RNG order for all four arms.
        rng.random()
        quality = int(rng.integers(71, 82))
        crop_seed = core.seed_int("crop-v1", self.epoch, index)
        crops = []
        for group, order in zip(self.groups, self.orders, strict=True):
            row = group[order[index]]
            image = core.open_rgb(row)
            if self.arm == "A1":
                image = core.jpeg(image, quality, 2)
            elif self.arm in ("A2", "A3"):
                side = runner.group_side(row, quality, self.epoch, index, 0)
                if self.arm == "A3":
                    image = runner.chain(image, side, quality)
                else:
                    image = image.resize((side, side), runner.LANCZOS)
                    image = image.resize((512, 512), runner.LANCZOS)
            crops.append(core.patches(image, seed=crop_seed, count=4))
        return np.stack(crops)


class Evaluation(runner.Evaluation):
    def __getitem__(self, index):
        if self.profile != "codec_bridge":
            return super().__getitem__(index)
        row = self.rows[index]
        rng = np.random.default_rng(core.seed_int("codec-bridge-dev-v1", row["image_id"]))
        quality = int(rng.choice((69, 73, 79, 83)))
        side = runner.group_side(row, quality, 0, index, 9)
        return core.patches(runner.chain(core.open_rgb(row), side, quality),
                            grid_points=self.grid_points)


def read_json(path):
    return json.loads(path.read_text())


def create_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint():
    sha = hashlib.sha256((P / "plan.json").read_bytes())
    return sha.hexdigest()


def plan():
    files = (Path(__file__), HERE / "job.sbatch", BASE / "experiment.py",
             runner.CORE_DIR / "model.py", runner.CORE_DIR / "grid_statistics.py",
             runner.CORE_DIR / "texture_statistics.py", runner.CORE_DIR / "experiment.py",
             runner.CORE_DIR / "protocol/manifest.csv")
    return {"arms": METHODS, "seed": 42, "epochs": 24, "updates_per_epoch": 200,
            "images_per_batch": 32, "patches_per_image": 4, "lr": .001,
            "min_lr": .00003, "weight_decay": .02,
            "selection": "highest worst-view AUROC on 800 select images, using a 3×3 grid",
            "selection_profiles": list(runner.PROFILES),
            "calibration": "maximize worst balanced accuracy on 400 calibrate images",
            "calibration_profiles": list(CAL_PROFILES), "scorer": "grid16",
            "reported_pixels": "original native train, validation and test images",
            "source_sha256": {str(p.relative_to(runner.REPO)): core.digest(p) for p in files},
            "test_accessed": False}


def configure():
    runner.ARMS = ARMS
    runner.SEEDS = dict.fromkeys(ARMS, 42)
    runner.CONFIG["arms"] = METHODS
    runner.PROTOCOL = P
    runner.PairedTraining = PairedTraining
    runner.Evaluation = Evaluation
    runner.config_digest = fingerprint
    runner.lock_development = lock_development


def lock_development(model, device, rows, arm, epoch, checkpoint, digest, workers):
    calibration = [row for row in rows if row["role"] == "calibrate"]
    assert len(calibration) == 400
    predictions = {profile: runner.predict(model, calibration, profile, device, workers, grid_points=4)
                   for profile in CAL_PROFILES}
    cutoffs, objective = core.calibrate_profiles([row["label"] for row in calibration], predictions)
    lock = {"arm": arm, "epoch": epoch, "scorer": "grid16",
            "checkpoint": str(checkpoint.relative_to(P)), "checkpoint_sha256": core.digest(checkpoint),
            "config_sha256": digest, "threshold": cutoffs["primary"],
            "calibration_objective": objective, "test_accessed": False}
    create_json(P / arm / "lock.json", lock)
    print(json.dumps(lock), flush=True)


def development_rows():
    core.load_protocol(runner.CORE_DIR / "protocol")
    rows = core.manifest(runner.CORE_DIR / "protocol")
    assert all(row["path"].startswith("dataset-new/dataset/train/") for row in rows)
    assert Counter((row["role"], row["label"]) for row in rows) == {
        (role, label): n for role, n in (("train", 3200), ("select", 400),
                                        ("calibrate", 200), ("review", 200))
        for label in (0, 1)
    }
    return rows


def reference_rows():
    checks = read_json(runner.CORE_DIR / "protocol/data_checks.json")["reference_check"]
    ref = runner.REPO / "fqm/submissions/exp-new-id-mapped-20261125.csv"
    template = core.DATA / "sample_submission.csv"
    assert core.digest(ref) == checks["reference_sha256"]
    assert core.digest(template) == checks["template_sha256"]
    rows = core.read_csv(ref)
    ids = [row["image_id"] for row in rows]
    assert len(ids) == len(set(ids)) == 1000 and all("/" not in item for item in ids)
    assert ids == [row["image_id"] for row in core.read_csv(template)]
    assert Counter(row["label"] for row in rows) == {"0": 500, "1": 500}
    return [dict(image_id=row["image_id"], label=int(row["label"]),
                 path=f"dataset-new/dataset/test/{row['image_id']}") for row in rows]


def use_cuda():
    assert torch.cuda.is_available(), "GPU required for scoring"
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")


def development_report(rows, predict, threshold):
    training = [row for row in rows if row["role"] == "train"]
    validation = [row for row in rows if row["role"] != "train"]
    train_scores = predict(training)
    val_scores = predict(validation)
    review = np.array([row["role"] == "review" for row in validation])
    labels = np.array([row["label"] for row in validation])
    return {"train": core.metrics([row["label"] for row in training], train_scores, threshold),
            "validation_all": core.metrics(labels, val_scores, threshold),
            "validation_review": core.metrics(labels[review], val_scores[review], threshold)}


def evaluate(arm, workers):
    lock = read_json(P / arm / "lock.json")
    assert lock["test_accessed"] is False and lock["config_sha256"] == fingerprint()
    checkpoint = P / lock["checkpoint"]
    assert core.digest(checkpoint) == lock["checkpoint_sha256"]
    assert len(read_json(checkpoint.parent / "epochs.json")) == 24
    device = use_cuda()
    model = runner.build(arm).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    assert state["epoch"] == lock["epoch"] and state["config_sha256"] == lock["config_sha256"]
    model.load_state_dict(state["weights"])

    def predict(rows):
        return runner.predict(model, rows, "native", device, workers, grid_points=4)

    cutoff = lock["threshold"]
    report = development_report(development_rows(), predict, cutoff)
    test = reference_rows()
    scores = predict(test)
    report.update({"arm": arm, "epoch": lock["epoch"], "scorer": "grid16",
                   "test": core.metrics([row["label"] for row in test], scores, cutoff),
                   "test_evaluation": "offline reference labels"})
    core.write_csv(P / arm / "test_scores.csv", [dict(image_id=row["image_id"], label=row["label"],
                                                       score=float(score))
                                                 for row, score in zip(test, scores, strict=True)])
    create_json(P / arm / "results.json", report)
    print(json.dumps(report), flush=True)


def measure_a4(workers):
    device = use_cuda()
    sys.path.insert(0, str(R73))
    blend = load_script("blend73", R73 / "experiment.py")
    plan73, locks, paths = blend.inputs()
    protocol = R73 / "protocol"
    assert plan73 == read_json(protocol / "plan.json")
    assert blend.recipe() == read_json(protocol / "recipe.json")
    final_lock = read_json(protocol / "lock.json")
    assert final_lock["test_accessed"] is False
    assert final_lock["plan_sha256"] == core.digest(protocol / "plan.json")
    paths[blend.ANCHOR] = blend.R66 / "protocol/average.pt"
    models = {}
    for name in blend.WEIGHTS:
        checkpoint = paths[name]
        assert core.digest(checkpoint) == plan73["models"][name]["sha256"]
        model = blend.train.build(blend.ANCHOR).to(device)
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(state if name == blend.ANCHOR else state["weights"])
        models[name] = model.eval()

    def predict(rows):
        return blend.scores(models, locks, rows, "native", device, workers)[1]

    metrics = development_report(development_rows(), predict, final_lock["thresholds"]["primary"])
    prior = read_json(protocol / "test_results.json")["candidate"]
    verification = read_json(protocol / "verification.json")
    assert prior["accuracy"] == verification["accuracy"] == .829
    assert metrics["validation_review"]["accuracy"] == read_json(protocol / "review.json")["native"]["candidate"]["accuracy"]
    metrics.update({"arm": "A4", "scorer": "locked three-model ensemble",
                    "test": prior, "test_evaluation": "existing offline result, also confirmed on Kaggle by user"})
    create_json(P / "A4_results.json", metrics)
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "smoke", "train", "evaluate", "a4"))
    parser.add_argument("arm", nargs="?", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    configure()
    if args.stage == "freeze":
        P.mkdir(exist_ok=True)
        create_json(P / "plan.json", plan())
        return
    assert read_json(P / "plan.json") == plan()
    if args.stage == "a4":
        measure_a4(args.workers)
    elif args.stage == "evaluate":
        evaluate(args.arm, args.workers)
    else:
        runner.train(args.arm, args.workers, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
