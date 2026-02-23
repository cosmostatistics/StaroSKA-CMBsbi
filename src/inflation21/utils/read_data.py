import numpy as np
from typing import Tuple, List, Dict
import torch
import h5py
import logging

from .data_loader import normalize


def read_labels(files: List[str]) -> torch.Tensor:
    n_data = len(files)
    label = torch.empty((n_data, 9), dtype=torch.float32)

    for i in range(n_data):
        with h5py.File(files[i], "r") as f:
            label[i] = torch.from_numpy(f["parameter_values"][:]).to(torch.float32)

    label = normalize(label, key="parameter_values")
    return label


def read_cls_tt(files: List[str]) -> torch.Tensor:
    n_data = len(files)
    cls_tt = torch.empty((n_data, 215), dtype=torch.float32)

    for i in range(n_data):
        with h5py.File(files[i], "r") as f:
            cls_tt[i] = torch.from_numpy(f["cls_tt"][:]).to(torch.float32)

    cls_tt = normalize(cls_tt, key="cls_tt")
    return cls_tt


def read_ska_ps(files: List[str]) -> torch.Tensor:
    n_data = len(files)
    ps = torch.empty((n_data, 60, 14), dtype=torch.float32)
    for i in range(n_data):
        with h5py.File(files[i], "r") as f:
            ps[i] = torch.from_numpy(f["ps"][:]).to(torch.float32)

    ps = normalize(ps, key="ps_21cm")
    return ps


def read_delta_tb(files: List[str]) -> torch.Tensor:
    n_data = len(files)
    delta_tb = torch.empty((n_data, 70, 70, 1000), dtype=torch.float32)

    for i, path in enumerate(files):
        with h5py.File(path, "r") as f:
            delta_tb[i] = torch.from_numpy(f["delta_tb"][:]).to(torch.float32)

    delta_tb = normalize(delta_tb, key="delta_tb").float()  # keep it float32
    return delta_tb


def prepare(paths: List[str], device: str, data_type: List[str] = ["ska"]) -> Dict:
    """
    Reads the data and converts it to PyTorch tensors.

    Args:
        paths (List[str]): A list of file paths.
        device (str): The device to move the tensors to.

    Returns:


    """
    # read in all the files matching the given pattern
    data = {}
    if "ska" in data_type:
        delta_tb = read_delta_tb(paths)
        delta_tb_tensor = delta_tb.unsqueeze(1).to(device)
        data["delta_tb"] = delta_tb_tensor
    if "planck" in data_type:
        cls_tt = read_cls_tt(paths)
        data["cls_tt"] = cls_tt.to(device)
    if "ska_ps" in data_type:
        ps_tensor = read_ska_ps(paths)
        ps_tensor = ps_tensor.unsqueeze(0).to(device)
        data["ska_ps"] = ps_tensor
    labels = read_labels(paths)
    labels_tensor = labels.to(device)
    data["parameter_values"] = labels_tensor
    return data
