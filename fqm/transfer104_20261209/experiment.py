"""Test geometric score averaging on the frozen incumbent."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
BASE = HERE.parent / "transfer103_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("validated_scores", BASE)
fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fusion)
blend, core, shared = fusion.blend, fusion.core, fusion.shared
PROFILES = fusion.PROFILES
IDENTITY = "native_orientation"
FLIPS = "reflected_or_half_turn"
QUARTER = "quarter_turn"
TRANSFORMS = {IDENTITY: ((0, False),), FLIPS: ((0, True), (2, False), (2, True)),
              QUARTER: ((1, False), (3, False))}
OPTIONS = (
    {IDENTITY: 1.},
    {IDENTITY: .75, FLIPS: .25},
    {IDENTITY: .50, FLIPS: .50},
    {IDENTITY: .75, QUARTER: .25},
    {IDENTITY: .60, FLIPS: .30, QUARTER: .10},
)


def reorient(patches, turns, reflect):
    if not turns and not reflect:
        return patches
    grid = patches.unflatten(1, (4, 4))
    if reflect:
        grid = grid.flip((2, 5))
    if turns:
        grid = grid.rot90(turns, (1, 2)).rot90(turns, (4, 5))
    return grid.flatten(1, 2).contiguous()


def setup():
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    models, locks, _, records = blend.load_members(device, {}, ())
    return device, models, locks, records


@torch.inference_mode()
def score(rows, profiles, groups, device, models, locks, workers):
    quadrants = torch.as_tensor(shared.gap.QUADRANTS, device=device)
    result = {}
    for profile in profiles:
        values = {key: [] for key in groups}
        for inputs in core.loader(blend.Evaluation(rows, profile), workers=workers, batch=12):
            pixels = inputs.to(device)
            for key in groups:
                transforms = TRANSFORMS[key]
                scores = []
                for turns, reflect in transforms:
                    tiles = reorient(pixels, turns, reflect)
                    regions = tiles[:, quadrants].flatten(0, 1)
                    prediction = 0.
                    for member, model in models.items():
                        full = model(tiles).float().softmax(dim=1)[:, 1]
                        if locks[member]["scorer"] == "quadrant_mean":
                            part = model(regions).float().softmax(dim=1)[:, 1].reshape(len(tiles), 4)
                            full = .5 * (full + part.mean(dim=1))
                        prediction = prediction + blend.base.WEIGHTS[member] * full.double()
                    scores.append(prediction)
                values[key].append(torch.stack(scores).mean(dim=0).cpu().numpy())
        result[profile] = {key: np.concatenate(parts) for key, parts in values.items()}
        assert all(v.shape == (len(rows),) and np.isfinite(v).all() for v in result[profile].values())
        print("scored", profile, len(rows), flush=True)
    return result


def recipe(records):
    return {"transforms": {k: [list(t) for t in v] for k, v in TRANSFORMS.items()},
            "options": list(OPTIONS), "profiles": list(PROFILES), "model": records,
            "code": core.digest(Path(__file__)), "test_accessed": False}


def develop(workers):
    device, models, locks, records = setup()
    manifest = core.manifest(blend.FAMILY_ROOT)
    assert all(row["path"].startswith("dataset-new/dataset/train/") for row in manifest)
    rows = {role: [row for row in manifest if row["role"] == role]
            for role in ("select", "calibrate", "review")}
    assert [len(group) for group in rows.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    plan_path = PROTOCOL / "plan.json"
    shared.create(plan_path, recipe(records))
    arguments = (device, models, locks, workers)
    baseline = OPTIONS[0]
    selected = score(rows["select"], PROFILES, TRANSFORMS, *arguments)
    labels = [row["label"] for row in rows["select"]]
    trials = [(weights, fusion.roc_views(selected, labels, weights)) for weights in OPTIONS]
    candidate, _ = max(trials, key=lambda t: (min(t[1].values()), np.mean(list(t[1].values())),
                                              t[0][IDENTITY]))
    review = score(rows["review"], PROFILES, candidate, *arguments)
    labels = [row["label"] for row in rows["review"]]
    before = fusion.roc_views(review, labels, baseline)
    after = fusion.roc_views(review, labels, candidate)
    gains = [after[p] - before[p] for p in PROFILES]
    weights = candidate if np.mean(gains) > 0 and min(gains) >= -.01 else baseline
    if weights == baseline:
        cutoff = shared.read(blend.BASE_LOCK)["thresholds"]["primary"]
    else:
        cal = score(rows["calibrate"], PROFILES, weights, *arguments)
        cutoff = core.calibrate_profiles([row["label"] for row in rows["calibrate"]],
                                         blend.fused(cal, weights))[0]["primary"]
    shared.create(PROTOCOL / "selection.json", {"trials": trials, "picked": candidate,
                                                 "review_baseline": before, "review_candidate": after})
    shared.create(PROTOCOL / "lock.json", {"weights": weights, "threshold": cutoff, "test_accessed": False,
                                           "plan_sha256": core.digest(plan_path)})
    print("locked", weights, cutoff, dict(zip(PROFILES, gains, strict=True)), flush=True)


def evaluate(workers):
    plan_path = PROTOCOL / "plan.json"
    lock_path = PROTOCOL / "lock.json"
    lock = shared.read(lock_path)
    assert not lock["test_accessed"] and lock["plan_sha256"] == core.digest(plan_path)
    if lock["weights"] == OPTIONS[0]:
        print("Development retained the incumbent.", flush=True)
        return
    device, models, locks, records = setup()
    assert recipe(records) == shared.read(plan_path)
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock_path)})
    source = load_reference()
    values = score(source, ("native",), lock["weights"], device, models, locks, workers)
    scores = blend.fused(values, lock["weights"])["native"]
    summary = core.metrics([row["label"] for row in source], scores, lock["threshold"])
    shared.create(PROTOCOL / "test_results.json", summary)
    core.write_csv(PROTOCOL / "test_scores.csv", [dict(image_id=row["image_id"], score=float(probability))
                                                 for row, probability in zip(source, scores, strict=True)])
    print(summary, flush=True)


def load_reference():
    checks = shared.read(blend.FAMILY_ROOT / "data_checks.json")["reference_check"]
    ref = core.REPO / "fqm/submissions/exp-new-id-mapped-20261125.csv"
    tpl = core.DATA / "sample_submission.csv"
    assert core.digest(ref) == checks["reference_sha256"] and core.digest(tpl) == checks["template_sha256"]
    reference = core.read_csv(ref)
    ids = [r["image_id"] for r in reference]
    assert ids == [r["image_id"] for r in core.read_csv(tpl)]
    assert len(ids) == len(set(ids)) == 1000 and all(Path(i).name == i for i in ids)
    assert sorted(int(r["label"]) for r in reference) == [0] * 500 + [1] * 500
    return [dict(image_id=row["image_id"], label=int(row["label"]),
                 path=f"dataset-new/dataset/test/{row['image_id']}") for row in reference]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("develop", "evaluate", "check"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "develop":
        develop(args.workers)
    elif args.stage == "evaluate":
        evaluate(args.workers)
    else:
        image = torch.arange(64).reshape(8, 8)
        tiles = image.reshape(4, 2, 4, 2).permute(0, 2, 1, 3).reshape(1, 16, 1, 2, 2)
        for group in TRANSFORMS.values():
            for turns, reflect in group:
                moved = reorient(tiles, turns, reflect)[0, :, 0].reshape(4, 4, 2, 2)
                merged = moved.permute(0, 2, 1, 3).reshape(8, 8)
                expected = (image.flip((1,)) if reflect else image).rot90(turns)
                torch.testing.assert_close(merged, expected)
