from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from marketreason.data.graph_tensors import GraphArrays, load_graph_arrays, save_graph_arrays

from .graph_utils import corr_graph_topk

__all__ = ["GraphArrays", "GraphSnapshotDataset", "load_graph_arrays", "save_graph_arrays"]


class GraphSnapshotDataset(Dataset):
    """Turns prebuilt arrays into PyG `Data` snapshots.

    Each item is one *date snapshot* graph containing all stocks as nodes.
    Graph edges are computed from the **past log-return window** in `price[..., 0]`
    if your feature 0 is Log_Ret (as in this scaffold).
    """

    def __init__(
        self,
        arrays: GraphArrays,
        topk: int,
        corr_window: int,
        use_abs_corr: bool = True,
        text_dim: int | None = None,
    ):
        self.arr = arrays
        self.topk = topk
        self.corr_window = corr_window
        self.use_abs_corr = use_abs_corr
        self.text_dim = (
            int(text_dim)
            if text_dim is not None
            else (int(arrays.text.shape[-1]) if arrays.text.shape[-1] else 768)
        )

        if self.text_dim < 1:
            raise ValueError("text_dim must be positive")

    def __len__(self) -> int:
        return int(self.arr.price.shape[0])

    def __getitem__(self, idx: int) -> Data:
        price = torch.tensor(self.arr.price[idx], dtype=torch.float32)  # [S,L,F]
        if self.arr.text.shape[-1]:
            text = torch.tensor(self.arr.text[idx], dtype=torch.float32)  # [S,D]
        else:
            text = torch.zeros((price.shape[0], self.text_dim), dtype=torch.float32)
        mask = torch.tensor(self.arr.text_mask[idx].astype(np.float32), dtype=torch.float32)  # [S]
        price_mask_array = self.arr.resolved_price_mask()[idx]
        node_mask_array = self.arr.resolved_node_mask()[idx]
        label_mask_array = self.arr.resolved_label_mask()[idx]
        price_mask = torch.tensor(price_mask_array, dtype=torch.bool)
        node_mask = torch.tensor(node_mask_array, dtype=torch.bool)
        label_mask = torch.tensor(label_mask_array, dtype=torch.bool)
        y_reg = torch.tensor(self.arr.future_ret[idx], dtype=torch.float32)  # [S] or [S,H]
        if y_reg.ndim == 1:
            y = y_reg
            y_reg = y_reg.unsqueeze(-1)  # [S,1] for consistent regression code
        else:
            y = y_reg[:, -1].clone()  # default scalar label: last horizon

        # Build correlation graph from log returns (assumed feature 0) over the tail window.
        # returns_window: [S, W]
        L = price.shape[1]
        w = min(self.corr_window, L)
        graph_nodes = node_mask_array & price_mask_array[:, -w:, 0].all(axis=1)
        graph_indices = np.flatnonzero(graph_nodes)
        if len(graph_indices) >= 2:
            returns_window = price[graph_indices, -w:, 0].cpu().numpy()
            local_edge_index, edge_attr = corr_graph_topk(
                returns_window,
                topk=self.topk,
                use_abs=self.use_abs_corr,
                add_self_loops=False,
            )
            edge_index = torch.tensor(
                graph_indices[local_edge_index.cpu().numpy()],
                dtype=torch.long,
            )
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 2), dtype=torch.float32)

        data = Data(
            price=price,
            price_mask=price_mask,
            node_mask=node_mask,
            label_mask=label_mask,
            text=text,
            text_mask=mask,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y_reg=y_reg,
            y=y,
            date=self.arr.dates[idx],
            label_date=self.arr.label_dates[idx] if self.arr.label_dates else None,
        )
        data.num_nodes = price.shape[0]
        return data
