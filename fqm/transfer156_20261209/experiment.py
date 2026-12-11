"""Gate a degradation specialist using synthetic processing on development images."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL = HERE / "protocol"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diagnostic = load("factorial_views", ROOT / "transfer150_20261209" / "diagnostic.py")
stats = load("pixel_statistics", ROOT / "transfer117_20261209" / "experiment.py")
specialist = load("specialist", ROOT / "transfer151_20261209" / "experiment.py")
replay = diagnostic.replay
core, shared = replay.core, replay.shared
MAIN = tuple(replay.VIEWS)
STRESS = ("stress74", "stress86")
MU = (0., .15, .25, .4)


def setup(device):
    anchor, _, threshold, provenance = replay.models(device)
    folder = ROOT / "transfer151_20261209" / "protocol"
    lock_path = folder / specialist.ARM / "lock.json"
    lock = shared.read(lock_path)
    path = folder / lock["checkpoint"]
    assert not lock["test_accessed"] and lock["scorer"] == "grid16"
    assert core.digest(path) == lock["checkpoint_sha256"]
    model = specialist.build(specialist.ARM).to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device)["weights"])
    provenance[str(lock_path.relative_to(ROOT))] = core.digest(lock_path)
    return anchor, model.eval(), threshold, provenance


@torch.inference_mode()
def collect(rows, views, anchor, expert, device):
    result = {}
    quadrants = torch.as_tensor(replay.shared.gap.QUADRANTS, device=device)
    for profile in views:
        dataset = (diagnostic.Samples(rows, 384, int(profile[-2:])) if profile in STRESS
                   else replay.blend.Evaluation(rows, profile))
        left, right, features = [], [], []
        for batch in core.loader(dataset, workers=6, batch=12):
            x = batch.to(device)
            p = anchor(x).float().softmax(1)[:, 1]
            q = anchor(x[:, quadrants].flatten(0, 1)).float().softmax(1)[:, 1].reshape(len(x), 4)
            a = .5 * (p + q.mean(1))
            b = expert(x).float().softmax(1)[:, 1]
            extra = torch.stack((a, b, q.std(1, correction=0)), dim=1)
            left.extend(a.cpu().tolist())
            right.extend(b.cpu().tolist())
            features.append(torch.cat((stats.process_statistics(x), extra), dim=1).cpu().numpy())
        result[profile] = np.asarray(left), np.asarray(right), np.concatenate(features)
        print("scored", profile, len(rows), flush=True)
    return result


def fit(data, indices):
    x = np.concatenate([data[p][2][indices] for p in (*MAIN, *STRESS)])
    y = np.repeat([p in STRESS for p in (*MAIN, *STRESS)], len(indices))
    center, scale = x.mean(0), x.std(0).clip(.005)
    gate = LogisticRegression(C=.5, class_weight="balanced", max_iter=300)
    gate.fit((x - center) / scale, y)
    return {"center": center.tolist(), "scale": scale.tolist(),
            "coefficient": gate.coef_[0].tolist(), "intercept": float(gate.intercept_[0])}


def mix(data, gate, maximum):
    result = {}
    for profile, (original, specialist_scores, x) in data.items():
        posterior = expit(((x - gate["center"]) / gate["scale"]) @ gate["coefficient"] + gate["intercept"])
        w = maximum * posterior
        result[profile] = original + w * (specialist_scores - original)
    return result


def operating(y, p, threshold):
    predicted = p >= threshold
    return float(.5 * (predicted[y == 1].mean() + (~predicted[y == 0]).mean()))


def choose(scores, labels, base_threshold):
    oof = {weight: {p: np.empty(len(labels), dtype=bool) for p in scores} for weight in MU}
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for train, holdout in folds.split(labels, labels):
        gate = fit(scores, train)
        for weight, work in oof.items():
            values = mix(scores, gate, weight)
            threshold = base_threshold if weight == 0 else core.calibrate_profiles(
                labels[train], {p: values[p][train] for p in MAIN})[0]["primary"]
            for p, s in values.items():
                work[p][holdout] = s[holdout] >= threshold
    report = {weight: {p: operating(labels, x, .5) for p, x in values.items()}
              for weight, values in oof.items()}
    reference = report[0.]
    eligible = [weight for weight in MU
                if min(report[weight][p] - reference[p] for p in MAIN) >= -.01 - 1e-12
                and np.mean([report[weight][p] - reference[p] for p in MAIN]) >= -.003 - 1e-12]
    chosen = max(eligible, key=lambda w: (min(report[w][p] for p in STRESS), -w))
    return chosen, report


def main():
    torch.set_num_threads(4)
    device = specialist.wave.ablation.use_cuda()
    anchor, expert, base_cutoff, provenance = setup(device)
    rows = core.manifest(replay.blend.FAMILY_ROOT)
    assert all(r["path"].startswith("dataset-new/dataset/train/") for r in rows)
    groups = {role: [r for r in rows if r["role"] == role] for role in ("select", "calibrate", "review")}
    assert [len(group) for group in groups.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    plan = PROTOCOL / "plan.json"
    shared.create(plan, {"sources": provenance, "maximum_weights": list(MU), "main": list(MAIN),
                         "stress": list(STRESS), "code": core.digest(Path(__file__)), "test_accessed": False})
    sample = collect(groups["select"], (*MAIN, *STRESS), anchor, expert, device)
    y = np.array([r["label"] for r in groups["select"]])
    maximum, trial = choose(sample, y, base_cutoff)
    gate = fit(sample, np.arange(len(y)))
    threshold = base_cutoff
    if maximum:
        cal = mix(collect(groups["calibrate"], MAIN, anchor, expert, device), gate, maximum)
        threshold = core.calibrate_profiles([r["label"] for r in groups["calibrate"]], cal)[0]["primary"]
    lock = PROTOCOL / "lock.json"
    shared.create(lock, {"threshold": threshold, "maximum": maximum, "gate": gate, "selection": trial,
                         "plan_sha256": core.digest(plan), "test_accessed": False})
    print("locked", maximum, threshold, flush=True)
    review = mix(collect(groups["review"], (*MAIN, *STRESS), anchor, expert, device), gate, maximum)
    shared.create(PROTOCOL / "review.json", {p: core.metrics([r["label"] for r in groups["review"]], v, threshold)
                                            for p, v in review.items()})
    if not maximum:
        return
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = replay.geometry.load_reference()
    scores = mix(collect(test, ("native",), anchor, expert, device), gate, maximum)["native"]
    result = core.metrics([r["label"] for r in test], scores, threshold)
    shared.create(PROTOCOL / "test_results.json", result)
    core.write_csv(PROTOCOL / "test_scores.csv", [dict(image_id=r["image_id"], score=float(p))
                                                 for r, p in zip(test, scores, strict=True)])
    print(result, flush=True)


if __name__ == "__main__":
    main()
