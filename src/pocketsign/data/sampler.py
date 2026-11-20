import torch
from torch.utils.data import Sampler


class LengthBucketBatchSampler(Sampler):
    """
    Batch clips of similar length together.

    collate_fn pads every clip in a batch up to the batch's longest clip, so a
    batch of 15-frame clips that happens to contain one 69-frame clip is more
    than two thirds padding. Grouping similar lengths cuts that: the batch is
    only as long as it needs to be.

    Randomness is kept in two places so this is not a fixed curriculum:
      * the epoch is shuffled first, then cut into pools of pool_batches
        batches; only inside a pool are clips sorted by length, so which clips
        meet each other still changes every epoch;
      * the finished batches are emitted in random order.

    Lengths are the raw frame counts from the HDF5. Temporal filters and
    augmentations can change a clip's length afterwards, so this is a good
    grouping rather than an exact one -- which is all it needs to be, since
    correctness comes from masked_mean(), not from here.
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
