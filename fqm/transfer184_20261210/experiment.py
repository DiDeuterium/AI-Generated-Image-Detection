"""Screen texture ensembles under class-neutral resizing and compression."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "transfer156_20261209" / "experiment.py"
spec = importlib.util.spec_from_file_location("gated_detector", SOURCE)
gated = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gated)
core, shared = gated.core, gated.shared
PROTOCOL = HERE / "protocol"
MAIN = gated.MAIN
STRESS = {
    "neutral_448_82": (448, 82),
    "neutral_384_77": (384, 77),
    "neutral_384_no_jpeg": (384, None),
    "neutral_512_77": (512, 77),
}
MEMBERS = {
    "multiscale": "transfer181_20261210",
    "mixed_statistics": "transfer182_20261210",
    "worst_two_views": "transfer183_20261210",
}
ANCHOR = "gated"
RECIPES = {ANCHOR: {}, "all_three": dict.fromkeys(MEMBERS, .08)}
for member in MEMBERS:
    for weight in (.12, .24):
        RECIPES[f"{member}_{int(100 * weight)}"] = {member: weight}


def load_members(device):
    models, records = {}, {}
    for name, parent in MEMBERS.items():
        path = ROOT / parent / "experiment.py"
        spec = importlib.util.spec_from_file_location("member_" + name, path)
        arm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arm)
        protocol = path.parent / "protocol"
        lock_path = protocol / arm.ARM / "lock.json"
        lock = shared.read(lock_path)
        weights = protocol / lock["checkpoint"]
        assert not lock["test_accessed"]
        assert core.digest(weights) == lock["checkpoint_sha256"]
        model = arm.build(arm.ARM).to(device)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location=device)["weights"])
        models[name] = (model.eval(), lock["scorer"])
        records[name] = {"source": core.digest(path), "lock": core.digest(lock_path),
                         "weights": core.digest(weights), "scorer": lock["scorer"]}
    return models, records


def scores_in_view(model, scorer, x, quadrants):
    primary = model(x).float().softmax(1)[:, 1]
    if scorer == "grid16":
        return primary
    assert scorer == "quadrant_mean"
    regions = x[:, quadrants].flatten(0, 1)
    parts = model(regions).float().softmax(1)[:, 1].reshape(len(x), 4)
    return .5 * (primary + parts.mean(1))


@torch.inference_mode()
def collect(rows, views, anchor, expert, gate, members, device):
    quadrants = torch.as_tensor(gated.replay.shared.gap.QUADRANTS, device=device)
    values = {}
    for view in views:
        dataset = (gated.diagnostic.Samples(rows, *STRESS[view]) if view in STRESS
                   else gated.replay.blend.Evaluation(rows, view))
        result = {name: [] for name in (ANCHOR, *members)}
        for batch in core.loader(dataset, workers=6, batch=12):
            x = batch.to(device)
            p = anchor(x).float().softmax(1)[:, 1]
            q = anchor(x[:, quadrants].flatten(0, 1)).float().softmax(1)[:, 1].reshape(len(x), 4)
            a = .5 * (p + q.mean(1))
            b = expert(x).float().softmax(1)[:, 1]
            extra = torch.stack((a, b, q.std(1, correction=0)), dim=1)
            features = torch.cat((gated.stats.process_statistics(x), extra), dim=1).cpu().numpy()
            block = gated.mix({view: (a.cpu().numpy(), b.cpu().numpy(), features)}, gate["gate"], gate["maximum"])
            result[ANCHOR].append(block[view])
            for name, (model, scorer) in members.items():
                result[name].append(scores_in_view(model, scorer, x, quadrants).cpu().numpy())
        values[view] = {name: np.concatenate(parts) for name, parts in result.items()}
        print("scored", view, len(rows), flush=True)
    return values


def combine(columns, recipe):
    if not recipe:
        return columns[ANCHOR]
    transform = lambda values: logit(np.clip(values, 1e-5, 1 - 1e-5))
    base = (1 - sum(recipe.values())) * transform(columns[ANCHOR])
    return expit(base + sum(w * transform(columns[m]) for m, w in recipe.items()))


def calibrate(labels, probabilities):
    return core.calibrate_profiles(labels, {v: probabilities[v] for v in MAIN})[0]["primary"]


def choose(raw, labels, incumbent_threshold):
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(labels, labels))
    trials = {}
    for name, recipe in RECIPES.items():
        probabilities = {view: combine(columns, recipe) for view, columns in raw.items()}
        predicted = {view: np.empty(len(labels), dtype=bool) for view in raw}
        for fit, holdout in folds:
            threshold = incumbent_threshold if not recipe else calibrate(
                labels[fit], {view: values[fit] for view, values in probabilities.items()})
            for view, values in probabilities.items():
                predicted[view][holdout] = values[holdout] >= threshold
        trials[name] = {v: gated.operating(labels, scores, .5) for v, scores in predicted.items()}
    reference = trials[ANCHOR]
    eligible = [name for name, result in trials.items()
                if min(result[v] - reference[v] for v in MAIN) >= -.01 - 1e-12
                and np.mean([result[v] - reference[v] for v in MAIN]) >= -.003 - 1e-12]
    def key(name):
        shifts = np.asarray([trials[name][v] - reference[v] for v in STRESS])
        return shifts.mean() + .40 * shifts.min(), -sum(RECIPES[name].values())
    winner = max(eligible, key=key)
    if key(winner)[0] < .0025:
        winner = ANCHOR
    return winner, trials


def main():
    torch.set_num_threads(4)
    device = gated.specialist.wave.ablation.use_cuda()
    anchor, expert, _, provenance = gated.setup(device)
    members, sources = load_members(device)
    previous = gated.PROTOCOL / "lock.json"
    gate = shared.read(previous)
    rows = core.manifest(gated.replay.blend.FAMILY_ROOT)
    assert all(r["path"].startswith("dataset-new/dataset/train/") for r in rows)
    groups = {name: [r for r in rows if r["role"] == name] for name in ("select", "calibrate", "review")}
    assert [len(v) for v in groups.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    plan = PROTOCOL / "plan.json"
    shared.create(plan, {"base_lock": core.digest(previous), "base_models": provenance, "members": sources,
                         "standard_views": list(MAIN), "class_neutral_stress": STRESS, "recipes": RECIPES,
                         "code": core.digest(Path(__file__)), "test_accessed": False})

    def labels(role):
        return np.asarray([r["label"] for r in groups[role]])

    def score(rows, views, name):
        recipe = RECIPES[name]
        subset = {member: members[member] for member in recipe}
        raw = collect(rows, views, anchor, expert, gate, subset, device)
        return {view: combine(columns, recipe) for view, columns in raw.items()}

    views = (*MAIN, *STRESS)
    raw = collect(groups["select"], views, anchor, expert, gate, members, device)
    winner, trials = choose(raw, labels("select"), gate["threshold"])
    threshold = gate["threshold"] if winner == ANCHOR else calibrate(
        labels("calibrate"), score(groups["calibrate"], MAIN, winner))
    lock = PROTOCOL / "lock.json"
    shared.create(lock, {"winner": winner, "threshold": threshold, "select_trials": trials,
                         "plan_sha256": core.digest(plan), "test_accessed": False})
    print("locked", winner, threshold, flush=True)
    review = score(groups["review"], views, winner)
    shared.create(PROTOCOL / "review.json", {v: core.metrics(labels("review"), p, threshold)
                                            for v, p in review.items()})
    if winner == ANCHOR:
        return
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = gated.replay.geometry.load_reference()
    test_scores = score(test, ("native",), winner)["native"]
    metrics = core.metrics([r["label"] for r in test], test_scores, threshold)
    shared.create(PROTOCOL / "test_results.json", metrics)
    core.write_csv(PROTOCOL / "test_scores.csv", [{"image_id": r["image_id"], "score": float(p)}
                                                 for r, p in zip(test, test_scores, strict=True)])
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
