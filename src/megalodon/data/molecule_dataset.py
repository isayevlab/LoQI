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



from os.path import join

import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from rdkit.Chem.rdchem import Mol


class MoleculeDataset(InMemoryDataset):
    def __init__(
            self,
            root,
            processed_folder,
            split,
            transform=None,
            pre_transform=None,
            pre_filter=None,
    ):
        super().__init__(root, transform, pre_transform, pre_filter)
        self.root = root
        self.processed_folder = processed_folder
        self.split = split

        # Load with PyTorch 2.6+ security compliance - add safe globals for PyTorch Geometric
        with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage, Mol]):
            ds = torch.load(self.processed_paths[0])
        self.data, self.slices = ds[0], ds[1]

    def get(self, idx):
        data = super().get(idx)
        if self.split != "train":
            # Stable global position for capped validation across batch sizes and ranks.
            data.record_id = int(idx)
        return data

    @property
    def processed_dir(self) -> str:
        return join(self.root, self.processed_folder)

    @property
    def processed_file_names(self):
        h = "h"
        return [
            f"{self.split}_{h}.pt",
        ]
