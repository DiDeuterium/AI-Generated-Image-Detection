"""Select a rank-model fusion and reflection policy on fixed development splits."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol"
ROOT = HERE.parent
ANCHOR = "image_rank"
PATCH = "patch_rank"
REFLECT = "reflected_image_rank"
ANCHOR_DIR = ROOT / "transfer136_20261209" / "protocol"
PATCH_ROOT = ROOT / "transfer144_20261209"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selection = load("ranking_selection", ROOT / "transfer133_20261209" / "experiment.py")
geometry = load("scoring_geometry", ROOT / "transfer104_20261209" / "experiment.py")
rank = load("local_ranking_models", PATCH_ROOT / "experiment.py")
blend, core, shared = selection.blend, selection.core, selection.shared
VIEWS = selection.VIEWS
RECIPES = ({ANCHOR: 1.}, {ANCHOR: .8, PATCH: .2}, {ANCHOR: .65, PATCH: .35},
           {ANCHOR: .5, PATCH: .5}, {ANCHOR: .75, REFLECT: .25},
           {ANCHOR: .6, PATCH: .25, REFLECT: .15})


def models(device):
    anchor_lock_path = ANCHOR_DIR / "lock.json"
    patch_lock_path = PATCH_ROOT / "protocol" / rank.ARM / "lock.json"
    anchor_lock, patch_lock = (shared.read(p) for p in (anchor_lock_path, patch_lock_path))
    a = ANCHOR_DIR / "average.pt"
    p = PATCH_ROOT / "protocol" / patch_lock["checkpoint"]
    assert patch_lock["scorer"] == "grid16"
    assert core.digest(a) == anchor_lock["avg_weights_sha256"]
    assert core.digest(p) == patch_lock["checkpoint_sha256"]
    anchor, patch = rank.rank.build(rank.rank.ARM), rank.build(rank.ARM)
    anchor.load_state_dict(torch.load(a, map_location="cpu", weights_only=True))
    patch.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["weights"])
    return (anchor.to(device).eval(), patch.to(device).eval(), anchor_lock["thresholds"]["rank_quadrant"],
            {str(f.relative_to(ROOT)): core.digest(f) for f in (a, p, anchor_lock_path, patch_lock_path)})


@torch.inference_mode()
def score(rows, profiles, names, anchor, patch, device, workers):
    regions = torch.as_tensor(shared.gap.QUADRANTS, device=device)

    def quadrant(tiles):
        grid = anchor(tiles).float().softmax(dim=1)[:, 1]
        part = anchor(tiles[:, regions].flatten(0, 1)).float().softmax(dim=1)[:, 1].reshape(len(tiles), 4)
        return .5 * (grid + part.mean(dim=1))

    result = {}
    for profile in profiles:
        columns = {name: [] for name in names}
        for batch in core.loader(blend.Evaluation(rows, profile), workers=workers, batch=12):
            tiles = batch.to(device)
            if ANCHOR in columns:
                columns[ANCHOR].extend(quadrant(tiles).cpu().tolist())
            if PATCH in columns:
                columns[PATCH].extend(patch(tiles).float().softmax(dim=1)[:, 1].cpu().tolist())
            if REFLECT in columns:
                variants = [quadrant(geometry.reorient(tiles, k, flip))
                            for k, flip in ((0, True), (2, False), (2, True))]
                columns[REFLECT].extend(torch.stack(variants).mean(dim=0).cpu().tolist())
        result[profile] = {name: np.asarray(v) for name, v in columns.items()}
        assert all(v.shape == (len(rows),) and np.isfinite(v).all() for v in result[profile].values())
        print("scored", profile, len(rows), flush=True)
    return result


def run(workers):
    device = rank.wave.ablation.use_cuda()
    torch.set_num_threads(4)
    anchor, patch, anchor_cutoff, records = models(device)
    rows = core.manifest(blend.FAMILY_ROOT)
    assert all(r["path"].startswith("dataset-new/dataset/train/") for r in rows)
    subsets = {role: [r for r in rows if r["role"] == role] for role in ("select", "calibrate", "review")}
    assert list(map(len, subsets.values())) == [800, 400, 400]
    PROTOCOL.mkdir(exist_ok=True)
    plan = PROTOCOL / "plan.json"
    shared.create(plan, {"recipes": RECIPES, "model_hashes": records, "views": VIEWS,
                         "code": core.digest(Path(__file__)), "test_accessed": False})
    selection.ANCHOR = ANCHOR
    blend.PROTOCOL = PROTOCOL
    scores, labels = {}, {}
    for role, subset in subsets.items():
        scores[role] = score(subset, VIEWS, (ANCHOR, PATCH, REFLECT), anchor, patch, device, workers)
        labels[role] = np.array([r["label"] for r in subset])
        blend.archive_development(role, subset, scores[role])
    weights, trials = selection.fit_selection(scores["select"], labels["select"], RECIPES, anchor_cutoff)
    cutoff = anchor_cutoff
    if weights != RECIPES[0]:
        cutoff = core.calibrate_profiles(labels["calibrate"], blend.fused(scores["calibrate"], weights))[0]["primary"]

    def operating(weights, threshold):
        return {p: selection.operating_accuracy(labels["review"], s >= threshold)
                for p, s in blend.fused(scores["review"], weights).items()}

    before, after = operating(RECIPES[0], anchor_cutoff), operating(weights, cutoff)
    if min(after.values()) < min(before.values()) - .005 or np.mean(list(after.values())) <= np.mean(list(before.values())):
        weights, cutoff = RECIPES[0], anchor_cutoff
    lock = PROTOCOL / "lock.json"
    shared.create(lock, {"weights": weights, "threshold": cutoff, "trials": trials, "review_anchor": before,
                         "review_candidate": after, "plan_sha256": core.digest(plan), "test_accessed": False})
    print("locked", weights, cutoff, flush=True)
    if weights == RECIPES[0]:
        return
    shared.create(PROTOCOL / "test_evaluation_started.json", {"lock_sha256": core.digest(lock)})
    test = geometry.load_reference()
    values = blend.fused(score(test, ("native",), weights, anchor, patch, device, workers), weights)["native"]
    result = core.metrics([r["label"] for r in test], values, cutoff)
    shared.create(PROTOCOL / "test_results.json", result)
    core.write_csv(PROTOCOL / "test_scores.csv",
                   [dict(image_id=r["image_id"], score=float(p)) for r, p in zip(test, values, strict=True)])
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args().workers)
