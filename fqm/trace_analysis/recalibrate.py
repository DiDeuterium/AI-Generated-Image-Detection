"""Condition-specific threshold diagnostic for the frozen TRACE main detector."""
import csv
import json

from run import core, device, gate, load, np, out, save, split, torch


@torch.inference_mode()
def main():
    cal, review = split("calibrate"), split("review")
    ids = [{r["image_id"] for r in group} for group in (cal, review)]
    assert all(len(s) == 400 for s in ids) and ids[0].isdisjoint(ids[1])
    assert {r["path"] for r in cal}.isdisjoint(r["path"] for r in review)
    y, labels = [np.asarray([r["label"] for r in group]) for group in (cal, review)]
    assert y.sum() == labels.sum() == 200
    base = load(265)
    folder = base.HERE / "protocol/full/average"
    lock = json.loads((folder / "lock.json").read_text())
    weights = folder / "average.pt"
    assert core.digest(weights) == lock["weights_sha256"]
    net = base.build("full")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.to(device).eval()
    regions = torch.as_tensor(gate.replay.shared.gap.QUADRANTS, device=device)
    cuts = {}
    rows = [dict(image_id=r["image_id"]) for r in cal]
    conditions = [(round(512*i/100), None) for i in (100,90,80,70,60,50)] + [(256,75)]
    for side, quality in conditions:
        key = f"{side}-{quality}"
        values = []
        dataset = gate.diagnostic.Samples(cal, side, quality)
        for batch in core.loader(dataset, workers=4, batch=10):
            x = batch.to(device)
            grid = net(x).float().softmax(1)[:,1]
            tiles = net(x[:,regions].flatten(0,1)).float().softmax(1)[:,1].reshape(len(x),4)
            values.extend((.5*(grid+tiles.mean(1))).cpu().tolist())
        for row, val in zip(rows, values, strict=True):
            row[key] = val
        cuts[key] = core.calibrate_profiles(y, {"native":np.array(values)})[0]["primary"]
        print(key, cuts[key], flush=True)
    core.write_csv(out/"calibration_scores.csv", rows)
    save("scale_thresholds", cuts)
    with (out/"full.csv").open() as f:
        scores = {r["image_id"]:r for r in csv.DictReader(f)}
    assert scores.keys() == ids[1]
    original = json.loads((out/"full.json").read_text())
    results = {}
    for key, cutoff in cuts.items():
        v = np.array([float(scores[r["image_id"]][key]) for r in review])
        fixed = core.metrics(labels, v, lock["threshold"])
        assert fixed == original[key]
        results[key] = dict(fixed=fixed, matched=core.metrics(labels, v, cutoff),
                            medians=[float(np.median(v[labels==i])) for i in (0,1)])
        print(key, results[key], flush=True)
    save("recalibration", results)


if __name__ == "__main__":
    main()
