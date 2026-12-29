# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Lossless size-aware batching for LoQI training and evaluation."""

import logging

import torch
from torch.utils.data import BatchSampler, DistributedSampler, RandomSampler, SequentialSampler
from torch_geometric.loader import DataLoader

from megalodon.data.size_sampler import SizeTailSampler, graph_sizes


class MiDiBatchSampler(BatchSampler):
    """Budget pairs before fetching samples. Partition complete batches exactly once.

    Training shuffles records within groups of equal capacity, then shuffles
    batches. The batch count is stable across epochs. Evaluation preserves
    dataset order and includes the final partial batch, without rank padding.
    """

    def __init__(self, sampler, batch_size, drop_last=False, *, reference_size=20, is_train=False):
        if drop_last or getattr(sampler, "drop_last", False):
            raise ValueError("MiDi requires drop_last=False for complete record coverage")
        super().__init__(sampler, batch_size, drop_last=False)
        if reference_size < 1:
            raise ValueError("reference_size must be positive")
        if isinstance(sampler, DistributedSampler):
            dataset = sampler.dataset
            self.world, self.rank = sampler.num_replicas, sampler.rank
        elif isinstance(sampler, (RandomSampler, SequentialSampler)):
            # Lightning rewraps predict loaders with a sequential sampler.
            dataset = sampler.data_source
            self.world, self.rank = 1, 0
            if torch.distributed.is_initialized():
                self.world, self.rank = torch.distributed.get_world_size(), torch.distributed.get_rank()
        else:
            raise TypeError("MiDi requires a sequential, random, distributed or size-tail sampler")
        if not is_train and 0 < len(dataset) < self.world:
            raise ValueError("MiDi evaluation requires at least one record per rank. Use fewer devices.")
        self.shuffle = getattr(sampler, "shuffle", isinstance(sampler, RandomSampler))
        sizes = graph_sizes(dataset)
        indices = sampler.expanded_indices if isinstance(sampler, SizeTailSampler) else torch.arange(len(dataset))
        if (sizes <= 0).any():
            raise ValueError("Cannot batch a graph without atoms")
        capacity = (batch_size * reference_size**2 // sizes[indices].square()).clamp_(1, batch_size)
        self.groups = []
        self.ranges = []
        if self.shuffle:
            capacities, order = capacity.sort()
            indices = indices[order]
            widths, counts = capacities.unique_consecutive(return_counts=True)
            start = 0
            for width, count in zip(widths.tolist(), counts.tolist()):
                stop = start + count
                self.groups.append((start, stop))
                self.ranges.extend((i, min(i + width, stop)) for i in range(start, stop, width))
                start = stop
        else:
            start = 0
            width = batch_size
            for index, limit in enumerate(capacity.tolist()):
                if index - start >= min(width, limit):
                    self.ranges.append((start, index))
                    start, width = index, batch_size
                width = min(width, limit)
            if start < len(indices):
                self.ranges.append((start, len(indices)))
        self.indices = indices

        # Equalize optimizer step counts by splitting batches, not dropping
        # records. Only all-singleton training can require duplicate padding.
        while len(self.ranges) % self.world:
            longest = max(range(len(self.ranges)), key=lambda i: self.ranges[i][1] - self.ranges[i][0])
            start, stop = self.ranges[longest]
            if stop - start == 1:
                if is_train:
                    missing = (-len(self.ranges)) % self.world
                    repeated = [self.ranges[i % len(self.ranges)] for i in range(missing)]
                    self.ranges.extend(repeated)
                break
            mid = (start + stop) // 2
            self.ranges[longest:longest + 1] = [(start, mid), (mid, stop)]
        logging.info("MiDi global records=%d batches=%d padding=%d ranks=%d",
                     len(indices), len(self.ranges), sum(b - a for a, b in self.ranges) - len(indices), self.world)

    def __len__(self):
        return len(range(self.rank, len(self.ranges), self.world))

    def __iter__(self):
        indices = self.indices
        order = range(len(self.ranges))
        if self.shuffle:
            generator = getattr(self.sampler, "generator", None)
            if isinstance(self.sampler, DistributedSampler):
                generator = torch.Generator().manual_seed(self.sampler.seed + self.sampler.epoch)
            indices = self.indices.clone()
            for start, stop in self.groups:
                permutation = torch.randperm(stop - start, generator=generator)
                indices[start:stop] = self.indices[start:stop][permutation]
            order = torch.randperm(len(self.ranges), generator=generator).tolist()
        for position in order[self.rank::self.world]:
            start, stop = self.ranges[position]
            yield indices[start:stop].tolist()


class MiDiDataloader(DataLoader):
    """PyG loader with a quadratic size budget and no collate-time filtering."""

    def __init__(self, dataset, batch_size=1, reference_size=20, shuffle=False,
                 follow_batch=None, exclude_keys=None, sampler=None, is_train=False,
                 batch_sampler=None, drop_last=False, **kwargs):
        if batch_sampler is None:
            if sampler is None:
                if torch.distributed.is_initialized():
                    sampler = DistributedSampler(dataset, shuffle=shuffle)
                else:
                    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
            batch_sampler = MiDiBatchSampler(
                sampler, batch_size, drop_last, reference_size=reference_size, is_train=is_train,
            )
        super().__init__(dataset, batch_sampler=batch_sampler, follow_batch=follow_batch,
                         exclude_keys=exclude_keys, **kwargs)
