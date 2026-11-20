"""Length-bucketing batch sampler (`--bucket_by_length=1`)."""

import torch
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler):
    """Batch clips of similar raw length together to reduce padding.

    Each epoch is shuffled and cut into pools of `pool_batches` batches; clips are sorted by length only
    inside a pool, and the resulting batches are emitted in random order.
    """

    def __init__(self, lengths, batch_size, pool_batches=50, generator=None,
                 drop_last=False):
        self.lengths = list(lengths)
        self.batch_size = int(batch_size)
        self.pool = max(1, int(pool_batches)) * self.batch_size
        self.generator = generator
        self.drop_last = bool(drop_last)

    def __len__(self):
        n = len(self.lengths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        order = torch.randperm(n, generator=self.generator).tolist()

        batches = []
        for start in range(0, n, self.pool):
            pool = order[start:start + self.pool]
            pool.sort(key=lambda i: self.lengths[i])
            for k in range(0, len(pool), self.batch_size):
                batch = pool[k:k + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        for i in torch.randperm(len(batches), generator=self.generator).tolist():
            yield batches[i]
