"""Train the native patch CNN with equal fake-image exposure across source sizes."""
import argparse
from pathlib import Path
import time

from PIL import Image
import torch

from lqy.codec_patch import labeled_data, tables_by_frequency
from lqy_resize_retrain import training_split
from native_patch_mixer import CONV_MODEL, EPOCHS, train_one
from native_texture_base import SEED


SIZES = (128, 256, 512, 1024)


class SizeBalancedOrder:
    def __init__(self, train):
        self.fake = torch.tensor([row.label == 1 for row in train])
        groups = {size: [] for size in SIZES}
        for index, row in enumerate(train):
            if not self.fake[index]:
                continue
            with Image.open(row.path) as image:
                width, height = image.size
            if width != height or width not in groups:
                raise ValueError(f"Unexpected generated source dimensions: {row.image_id}")
            groups[width].append(index)
        if not all(groups.values()):
            raise ValueError("Every generated size group must contain training images")
        self.groups = {size: torch.tensor(rows) for size, rows in groups.items()}
        self.quota, remainder = divmod(int(self.fake.sum()), len(self.groups))
        if remainder:
            raise ValueError("Equal group exposure requires an evenly divisible generated set")

    def summary(self):
        return {"generated_inputs_by_size": {size: len(rows) for size, rows in self.groups.items()},
                "generated_draws_per_size_per_epoch": self.quota}

    def __call__(self, order, epoch):
        rng = torch.Generator().manual_seed(SEED + 5000 + epoch)
        samples = []
        for rows in self.groups.values():
            cycles, remainder = divmod(self.quota, len(rows))
            for _ in range(cycles):
                samples.append(rows[torch.randperm(len(rows), generator=rng)])
            samples.append(rows[torch.randperm(len(rows), generator=rng)[:remainder]])
        fake_order = torch.cat(samples)
        balanced = order.clone()
        balanced[self.fake[order]] = fake_order[torch.randperm(len(fake_order), generator=rng)]
        return balanced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda")
    deadline = time.monotonic() + 80 * 60
    splits, metadata = labeled_data()
    train, calibration = training_split(splits["train"])
    sampler = SizeBalancedOrder(train)
    table = tables_by_frequency(splits["train"])[0][0]
    train_one(args.output, CONV_MODEL, train, calibration, table, metadata["split_sha256"],
              EPOCHS, device, deadline, sample_order=sampler)


if __name__ == "__main__":
    main()
