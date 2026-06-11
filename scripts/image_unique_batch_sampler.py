from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence


class UniqueImageBatchSampler:
    def __init__(
        self,
        image_ids: Sequence[int | str],
        batch_size: int,
        seed: int = 20260601,
        caption_rounds: int | None = None,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        groups: dict[str, list[int]] = defaultdict(list)
        for index, image_id in enumerate(image_ids):
            groups[str(image_id)].append(index)
        if not groups:
            raise ValueError("image_ids must not be empty")

        self.groups = dict(groups)
        self.image_keys = sorted(self.groups)
        self.batch_size = batch_size
        self.seed = seed
        self.caption_rounds = caption_rounds or max(len(indices) for indices in self.groups.values())
        if self.caption_rounds <= 0:
            raise ValueError("caption_rounds must be positive")
        self.drop_last = drop_last
        self._epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self._epoch)
        caption_orders = {}
        for image_key, indices in self.groups.items():
            order = list(indices)
            rng.shuffle(order)
            caption_orders[image_key] = order

        for round_index in range(self.caption_rounds):
            image_keys = list(self.image_keys)
            rng.shuffle(image_keys)
            batch = []
            for image_key in image_keys:
                order = caption_orders[image_key]
                batch.append(order[round_index % len(order)])
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            if batch and not self.drop_last:
                yield batch

        self._epoch += 1

    def __len__(self) -> int:
        sample_count = len(self.image_keys) * self.caption_rounds
        if self.drop_last:
            return sample_count // self.batch_size
        return math.ceil(sample_count / self.batch_size)
