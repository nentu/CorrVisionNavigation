import os

from torch.utils.data import Dataset
from torch.utils.data.dataset import ConcatDataset
from torch import nn
import numpy as np
import torch

NO_CACHE = -123


class CachedDataset(Dataset):
    def __init__(self, dataset, start_idx, disable_cache=False):
        super().__init__()
        self.dataset = dataset
        self.start_idx = start_idx

        if isinstance(dataset, ConcatDataset):
            self.datasets = self.dataset.datasets
        else:
            self.label_list = dataset.label_list
        self.disable_cache = disable_cache

    def __len__(self):
        return self.dataset.__len__()

    def __getitem__(self, index):
        img, lbl = self.dataset.__getitem__(index)
        if self.disable_cache:
            idx = NO_CACHE
        else:
            idx = index + self.start_idx

        img[0][0][0] = idx
        return img, lbl


def _color_index_pixel(tensor, center=0, r=1):
    """Replace the index pixel with average of nearby pixels to avoid affecting model output."""
    # Fixed indexing - tensor[batch_i] has shape [channels, height, width]
    # We're using first channel only
    sum_val = (
        tensor[0, center + r, 0]  # First channel, row center+r, column 0
        + tensor[0, 0, center + r]  # First channel, row 0, column center+r
        + tensor[
            0, center + r, center + r
        ]  # First channel, row center+r, column center+r
    )
    return sum_val / 3


def _get_id_list(tensor):
    """Extract index from (0,0,0) and replace it with color average."""
    idx_list = []
    batch_size = tensor.shape[0]

    # Create a copy to avoid modifying original during iteration
    modified_tensor = tensor.clone()

    for batch_i in range(batch_size):
        # Extract index from (batch_i, 0, 0, 0)
        idx = int(tensor[batch_i, 0, 0, 0].item())
        idx_list.append(idx)

        # Replace with color average
        modified_tensor[batch_i, 0, 0, 0] = _color_index_pixel(
            modified_tensor[batch_i], 0, 1
        )

    return np.array(idx_list), modified_tensor


class CachedModel(nn.Module):
    def __init__(self, model, cache_path="../cache/"):
        super().__init__()
        self.model = model
        self.cache_path = cache_path

        # Create cache directory if it doesn't exist
        os.makedirs(cache_path, exist_ok=True)

        # Initialize cache
        self.saved_idx = np.array([], dtype=np.int64)
        self.saved_emb = None
        self.idx_to_position = {}  # Map index to position in saved_emb
        self.prev_size = 0

        # Load existing cache
        self.load()

    def forward(self, x):
        # Extract indices and modify input tensor
        idx_list, modified_x = _get_id_list(x)
        idx_list = idx_list.astype(np.int64)

        # Find indices not in cache and are not NO_CACHE
        mask = (~np.isin(idx_list, self.saved_idx)) & (idx_list != NO_CACHE)
        new_indices = idx_list[mask]

        # Find NO_CACHE indices
        no_cache_mask = idx_list == NO_CACHE
        no_cache_indices = np.where(no_cache_mask)[0]

        if len(new_indices) > 0:
            # Get indices of new samples in the batch
            new_batch_indices = np.where(mask)[0]

            # Forward pass for new samples only
            new_embeddings = self.model.forward(modified_x[new_batch_indices])

            # Update cache (only for non-NO_CACHE indices)
            self.saved_idx = np.concatenate([self.saved_idx, new_indices])

            if self.saved_emb is None:
                self.saved_emb = new_embeddings.cpu()
            else:
                self.saved_emb = torch.cat(
                    [self.saved_emb, new_embeddings.cpu()], dim=0
                )

            # Update index mapping
            for i, idx in enumerate(new_indices):
                self.idx_to_position[idx] = len(self.saved_idx) - len(new_indices) + i

        # Compute embeddings for NO_CACHE indices (if any)
        no_cache_embeddings = None
        if len(no_cache_indices) > 0:
            no_cache_embeddings = self.model.forward(modified_x[no_cache_indices])

        # Build output by mapping each input to its cached embedding or NO_CACHE embedding
        output_list = []
        no_cache_idx = 0  # Counter for NO_CACHE embeddings

        for idx in idx_list:
            if idx == NO_CACHE:
                # Use computed NO_CACHE embedding
                if no_cache_embeddings is None:
                    # This shouldn't happen if code is correct
                    raise ValueError(f"NO_CACHE index found but no embeddings computed")
                output_list.append(no_cache_embeddings[no_cache_idx : no_cache_idx + 1])
                no_cache_idx += 1
            elif idx in self.idx_to_position:
                # Use cached embedding
                pos = self.idx_to_position[idx]
                output_list.append(self.saved_emb[pos : pos + 1])
            else:
                # This should not happen if code is correct
                raise ValueError(f"Index {idx} not found in cache")

        # Check cache size growth and save periodically
        if len(self.saved_idx) - self.prev_size >= 100:
            self.save()
            self.prev_size = len(self.saved_idx)

        # Combine and return on correct device
        output = torch.cat(output_list, dim=0)
        return output.to(device=x.device)

    def load(self):
        """Load cache from disk."""
        idx_path = os.path.join(self.cache_path, "idx.npy")
        emb_path = os.path.join(self.cache_path, "emb.th")

        if os.path.isfile(idx_path):
            self.saved_idx = np.load(idx_path)
            self.prev_size = len(self.saved_idx)

            # Rebuild index mapping
            self.idx_to_position = {idx: i for i, idx in enumerate(self.saved_idx)}

        if os.path.isfile(emb_path):
            self.saved_emb = torch.load(emb_path, map_location="cpu")
            # Safety check
            if len(self.saved_idx) != len(self.saved_emb):
                print(
                    f"Warning: Cache mismatch. Indices: {len(self.saved_idx)}, Embeddings: {len(self.saved_emb)}"
                )
                # Keep the smaller of the two
                min_len = min(len(self.saved_idx), len(self.saved_emb))
                self.saved_idx = self.saved_idx[:min_len]
                self.saved_emb = self.saved_emb[:min_len]
                self.idx_to_position = {idx: i for i, idx in enumerate(self.saved_idx)}

    def save(self):
        """Save cache to disk."""
        np.save(os.path.join(self.cache_path, "idx.npy"), self.saved_idx)
        torch.save(self.saved_emb, os.path.join(self.cache_path, "emb.th"))
        # print(f"Cache saved with {len(self.saved_idx)} entries")
