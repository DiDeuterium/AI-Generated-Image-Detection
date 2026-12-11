"""Learn to reweight local evidence without changing the locked detector's base score."""
import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "transfer184_20261210" / "experiment.py"
spec = importlib.util.spec_from_file_location("stress_views", BASE)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
gated, core, shared = screen.gated, screen.core, screen.shared
screen.MEMBERS = {"bispectrum": "transfer194_20261210"}
PROTOCOL = HERE / "protocol"
MAIN, STRESS = screen.MAIN, tuple(screen.STRESS)
VIEWS = (*MAIN, *STRESS)
FAMILIES = ((MAIN, .65), (STRESS, .35))
SCALES = (0., .30, .60, 1.)
PENALTY = .07


def logits(p):
    return logit(np.clip(p, 1e-5, 1 - 1e-5))


@torch.inference_mode()
def collect(rows, views, anchor, expert, regional_model, gate, device):
    regions = torch.as_tensor(gated.replay.shared.gap.QUADRANTS, device=device)
    results = {}
    for view in views:
        dataset = (gated.diagnostic.Samples(rows, *screen.STRESS[view]) if view in STRESS
                   else gated.replay.blend.Evaluation(rows, view))
        baseline, local, summaries = [], [], []
        for batch in core.loader(dataset, workers=6, batch=12):
            x = batch.to(device)
            tile = x[:, regions].flatten(0, 1)
            scores = [m(tile).float().softmax(1)[:, 1].reshape(len(x), 4)
                      for m in (anchor, expert, regional_model)]
            a, b, phase = scores
            original = .5 * (anchor(x).float().softmax(1)[:, 1] + a.mean(1))
            strong = expert(x).float().softmax(1)[:, 1]
            inputs = torch.stack((original, strong, a.std(1, correction=0)), dim=1)
            features = torch.cat((gated.stats.process_statistics(x), inputs), dim=1).cpu().numpy()
            parent = gated.mix({view: (original.cpu().numpy(), strong.cpu().numpy(), features)},
                               gate["gate"], gate["maximum"])[view]
            regional = .55 * a + .20 * b + .25 * phase
            pixels = gated.stats.process_statistics(tile).reshape(len(x), 4, -1)
            local_stat = torch.cat((pixels, (a - b).abs()[:, :, None], (a - phase).abs()[:, :, None],
                                    (regional - .5).abs()[:, :, None]), dim=2)
            baseline.append(logits(parent))
            local.append(logits(regional.cpu().numpy()).clip(-6., 6.))
            summaries.append(local_stat.cpu().numpy())
        results[view] = tuple(np.concatenate(part) for part in (baseline, local, summaries))
        print("scored", view, len(rows), flush=True)
    return results


def fit(raw, labels, rows, scale, incumbent_cutoff):
    if not scale:
        return {"scale": 0.}
    a, q, x = [np.concatenate([raw[v][i][rows] for v in VIEWS]) for i in range(3)]
    center = x.mean((0, 1))
    spread = x.std((0, 1)).clip(.01)
    x = torch.as_tensor(np.clip((x - center) / spread, -5, 5), dtype=torch.float64)
    a = torch.as_tensor(a - logits(incumbent_cutoff), dtype=torch.float64)
    q = torch.as_tensor(q - q.mean(1, keepdims=True), dtype=torch.float64)
    y = torch.as_tensor(np.tile(labels[rows], len(VIEWS)), dtype=torch.float64)
    row_weights = np.repeat([.65 / len(MAIN)] * len(MAIN) + [.35 / len(STRESS)] * len(STRESS), len(rows))
    row_weights = torch.as_tensor(row_weights / len(rows), dtype=torch.float64)

    def objective(params):
        coef = torch.tensor(params, dtype=torch.float64, requires_grad=True)
        alpha = (x @ coef).softmax(1)
        prediction = a + scale * (alpha * q).sum(1)
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(
            prediction, y, reduction="none") * row_weights).sum() + .5 * PENALTY * coef.square().sum()
        loss.backward()
        return float(loss.detach()), coef.grad.numpy()

    result = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
    assert result.success and np.isfinite(result.x).all()
    return {"scale": scale, "center": center.tolist(), "spread": spread.tolist(),
            "coefficients": result.x.tolist()}


def apply(raw, model):
    if not model["scale"]:
        return {v: expit(a) for v, (a, _, _) in raw.items()}
    results = {}
    for v, (a, q, x) in raw.items():
        weight = np.clip((x - model["center"]) / model["spread"], -5., 5.) @ model["coefficients"]
        weight = np.exp(weight - weight.max(axis=1, keepdims=True))
        weight /= weight.sum(axis=1, keepdims=True)
        results[v] = expit(a + model["scale"] * np.sum(weight * (q - q.mean(axis=1, keepdims=True)), axis=1))
    return results


def select(raw, y, cutoff):
    folds = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=42).split(y, y))
    trials = {}
    for scale in SCALES:
        decisions = {v: np.empty(len(y), dtype=bool) for v in VIEWS}
        for train, held in folds:
            predictions = apply(raw, fit(raw, y, train, scale, cutoff))
            threshold = cutoff if not scale else screen.calibrate(
                y[train], {v: p[train] for v, p in predictions.items()})
            for view, p in predictions.items():
                decisions[view][held] = p[held] >= threshold
        scores = {v: gated.operating(y, p, .5) for v, p in decisions.items()}
        trials[str(scale)] = {"by_view": scores, "utility": float(
            sum(weight * np.mean([scores[v] for v in views]) for views, weight in FAMILIES))}
    winner = max(SCALES, key=lambda scale: (trials[str(scale)]["utility"], -scale))
    return winner, trials


def main():
    torch.set_num_threads(2)
    device = gated.specialist.wave.ablation.use_cuda()
    anchor, expert, _, sources = gated.setup(device)
    models, files = screen.load_members(device)
    gate_path = gated.PROTOCOL / "lock.json"
    gate = shared.read(gate_path)
    rows = core.manifest(gated.replay.blend.FAMILY_ROOT)
    assert all(r["path"].startswith("dataset-new/dataset/train/") for r in rows)
    groups = {name: [r for r in rows if r["role"] == name] for name in ("select", "calibrate", "review")}
    assert [len(g) for g in groups.values()] == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    plan = PROTOCOL / "plan.json"
    shared.create(plan, {"base_lock": core.digest(gate_path), "base_models": sources, "local_model": files,
                         "scales": list(SCALES), "selection_families": FAMILIES,
                         "source_sha256": core.digest(Path(__file__)), "test_accessed": False})

    def labels(role):
        return np.asarray([r["label"] for r in groups[role]])

    def read(rows, views):
        return collect(rows, views, anchor, expert, models["bispectrum"][0], gate, device)

    raw = read(groups["select"], VIEWS)
    scale, report = select(raw, labels("select"), gate["threshold"])
    fitted = fit(raw, labels("select"), np.arange(len(groups["select"])), scale, gate["threshold"])
    cutoff = gate["threshold"] if not scale else screen.calibrate(
        labels("calibrate"), apply(read(groups["calibrate"], MAIN), fitted))
    lock = PROTOCOL / "lock.json"
    shared.create(lock, {"regional_weighting": fitted, "selection": report, "threshold": cutoff,
                         "plan_sha256": core.digest(plan), "test_accessed": False})
    print("locked", scale, cutoff, flush=True)
    review = apply(read(groups["review"], VIEWS), fitted)
    shared.create(PROTOCOL / "review.json", {v: core.metrics(labels("review"), p, cutoff)
                                            for v, p in review.items()})
    if not scale:
        return
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = gated.replay.geometry.load_reference()
    scores = apply(read(test, ("native",)), fitted)["native"]
    metrics = core.metrics([r["label"] for r in test], scores, cutoff)
    shared.create(PROTOCOL / "test_results.json", metrics)
    core.write_csv(PROTOCOL / "test_scores.csv", [{"image_id": r["image_id"], "score": float(p)}
                                                for r, p in zip(test, scores, strict=True)])
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
