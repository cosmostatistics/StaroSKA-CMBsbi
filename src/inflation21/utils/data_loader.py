import numpy as np
import gc
import os
from pathlib import Path
import torch
import h5py
import socket
import logging
import random
import shutil
from glob import glob
from omegaconf import DictConfig
from typing import List, Dict, Union, Tuple
from functools import partial
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from tqdm.contrib.concurrent import process_map
from tensordict import MemoryMappedTensor, tensorclass
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from ..utils.augmentations import RotateAndReflect
from ..utils.data_paths import get_data_path


KEYS = (
    "parameter_values",
    "delta_tb",
    "cls_tt",  # keys present in your h5 files, you could add more...
    "ps",
)

DTYPES = {
    "parameter_values": torch.float32,
    "delta_tb": torch.float32,
    "cls_tt": torch.float32,  # can set as you please, but probably best to keep f32
    "ps": torch.float32,  # power spectrum data
}

SHAPES = {
    "parameter_values": (9,),
    "delta_tb": (
        1,
        70,
        70,
        1000,
    ),  # set to match your data, 1 for the channel dimension
    "cls_tt": (215,),  # set to match your data
    "ps": (840,),  # shape of the power spectrum data
}

# set the min and max values for each parameter
MIN_VAL = torch.zeros(SHAPES["parameter_values"][0])
MAX_VAL = torch.zeros(SHAPES["parameter_values"][0])
with np.load(get_data_path("sim_bounds")) as f:
    for i, name in enumerate(f.keys()):
        MIN_VAL[i] = f[name][0]
        MAX_VAL[i] = f[name][1]


with np.load(
    "/remote/gpu07/schosser/Inflation21cmSBI/inflation21/simulate/calcfiles/cls_stat.npz"
) as f:
    CLS_MEAN = f["mean"]
    CLS_STD = f["std"]

with np.load(
    "/remote/gpu07/schosser/Inflation21cmSBI/inflation21/simulate/calcfiles/ps_min_max.npz"
) as f:
    PS_MIN = f["min"]
    PS_MAX = f["max"]

# pre‐load these at module scope so they’re not reloaded per‐sample
_PL = np.load(
    "/remote/gpu07/schosser/Inflation21cmSBI/inflation21/simulate/calcfiles/plik_lite_files.npz"
)
_PL_COV = torch.from_numpy(_PL["covmat"]).float()  # (215,215)
_CL = np.load("/remote/gpu07/schosser/Inflation21cmSBI/inflation21/simulate/calcfiles/cls_stat.npz")
_STD = torch.from_numpy(_CL["std"]).float()  # (215,)


def init_planck_noise():
    cov = _PL_COV
    L = torch.linalg.cholesky(cov)
    std = _STD
    return L, std


L_factor, CLS_STD_dev = init_planck_noise()


def add_planck_noise(
    tt: torch.Tensor, L: torch.Tensor, std: torch.Tensor, noise_std_cal: float = 0.0025
) -> torch.Tensor:
    """
    tt: (215)
    L: lower‐triangular Cholesky factor of covmat, shape (215,215)
    mean, std: shape (215,)
    Returns: tt * A^2 + standardized noise
    """
    D = tt.shape
    # draw standard normals directly on the correct device
    z = torch.randn(D)
    # correlate with L  → noise ~ N(0, cov)
    noise = z @ L.T  # (215)
    # standardize
    noise = noise / std  # (215)
    # absolute calibration factor
    A = torch.randn(1) * noise_std_cal + 1.0
    return tt * (A**2) + noise


augment = RotateAndReflect(include_identity=True, just_identity=False)


def augment_ska(data: torch.Tensor) -> torch.Tensor:
    all_idx = augment.idcs
    # choose random element from the augmentations
    idx = random.choice(all_idx)
    # apply the augmentation
    data = augment(data, idx)
    return data


@tensorclass
class LightconeData:
    """
    'delta_tb', shape (N_data, x, y, z): 21cm maps
    'parameter_values', shape (N_data, N_params): parameter vector
    'cls_tt', shape (N_data, N_bins): CMB power spectra
    """

    delta_tb: torch.Tensor
    parameter_values: torch.Tensor
    cls_tt: torch.Tensor
    ps: torch.Tensor

    # data_type attribute will control which keys are returned. If not set,
    # default to returning both.
    data_type: List[str] = None

    def __len__(self):
        return self.parameter_values.shape[0]

    def __getitem__(
        self, idx
    ) -> Tuple[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        # ───── target ─────
        y = self.parameter_values[idx]

        # ───── features ─────
        xs = []
        if self.data_type is None or "ska" in self.data_type:
            xs.append(augment_ska(self.delta_tb[idx]))
        if self.data_type is None or "planck" in self.data_type:
            xs.append(add_planck_noise(self.cls_tt[idx], L_factor, CLS_STD_dev))
        if self.data_type is None or "ska_ps" in self.data_type:
            xs.append(self.ps[idx])
        if len(xs) == 0:
            raise ValueError("No data type specified, cannot return features.")
        return xs, y

    @classmethod
    def from_memmap(
        cls,
        path: str,
        num_workers: int = 1,
        downsample: int = 1,
        max_sample: int = None,
        keys: List[str] = KEYS,
    ):
        """
        Read lightcone data as memory-mapped tensors. If the memory map does not yet exist, it will
        be created.

        Args:
        path: Directory containing lightcones as separate .h5 files.
        num_workers: Number of processes to use when writing the memmap. Ignored if memmap exists.
        """
        # find all h5 records
        files = glob(
            os.path.join(path, "run1*.h5")
        )  # all files start with run1 expect the actual data
        files.sort()
        files = files[:max_sample] if max_sample is not None else files
        size = len(files)

        # set up gpu cache directory
        if socket.gethostname() == "jerry":
            dest_path = "/scratch/schosser/"
            logging.info(f"Using scratch directory {dest_path}")
        else:
            dest_path = os.path.join(path, "cache")
            logging.info(f"Using cache directory {dest_path}")
        os.makedirs(dest_path, exist_ok=True)
        # check free space
        free_space = shutil.disk_usage(dest_path).free
        required_space = sum(np.prod(SHAPES[k]) * DTYPES[k].itemsize for k in keys) * size

        if free_space < required_space:
            execute = False
        else:
            execute = True
        # iterate keys and fill tensors
        tensors = {}
        for k in keys:
            if k == "delta_tb":
                filename = os.path.join(dest_path, f"{k}_{downsample}_{max_sample}.memmap")
                shape = (
                    size,
                    *(1, 70 // downsample, 70 // downsample, 1000 // downsample),
                )
            else:
                filename = os.path.join(dest_path, f"{k}_{max_sample}.memmap")
                shape = (size, *SHAPES[k])
            dtype = DTYPES[k]

            if os.path.exists(filename):  # read memmap from disk

                logging.info(f"Reading memmap '{os.path.basename(filename)}' from disk")
                tensors[k] = MemoryMappedTensor.from_filename(
                    filename=filename,
                    dtype=dtype,
                    shape=shape,
                )

            else:  # or write new memmap to disk
                #  if there is not enough space, skip memmap creation and abort
                if not execute:
                    logging.info(f"GPU cache directory is full, skipping memmap creation")
                    raise ValueError("GPU cache directory is full")

                logging.info(f"Writing memmap '{os.path.basename(filename)}' to disk")
                # create temp filename with randomness
                temp_name = filename + ".tmp"
                tensors[k] = MemoryMappedTensor.empty(  # placeholder
                    filename=temp_name,
                    dtype=dtype,
                    shape=shape,
                )

                process_map(  # fill in parallel
                    partial(
                        worker_func,
                        key=k,
                        files=files,
                        tensors=tensors,
                        downsample=downsample,
                    ),
                    range(size),
                    max_workers=num_workers,
                    chunksize=1,
                )
                # rename temp file to final name
                os.replace(temp_name, filename)

        # For keys not loaded, set attribute to None
        for k in set(KEYS) - set(keys):
            tensors[k] = None
        # return tensorclass dataset
        return cls(batch_size=[size], **tensors)


def normalize(data: torch.Tensor, key: str, downsample: int = 1) -> torch.Tensor:
    """
    Normalizes the input tensor based on the provided key.

    Parameters:
        data (torch.Tensor): The tensor to be normalized.
        key (str): A string indicating the type of normalization. Supported keys are:
            "delta_tb" - Normalizes differential brightness temperature differences by subtracting 0 and dividing by 1250.
            "parameter_values" - Scales model parameter values to the range [-1, 1] using the constants MIN_VAL and MAX_VAL.

    Returns:
        torch.Tensor: The normalized tensor.

    Raises:
        ValueError: If the provided key is not recognized.
    """
    if key == "delta_tb":
        mean = 0
        norm = 1250
        data = (data - mean) / norm
        if downsample > 1:
            data = data.unsqueeze(0).unsqueeze(0)
            data = F.avg_pool3d(data, kernel_size=downsample, stride=downsample)
            data = data.squeeze(0).squeeze(0)
    elif key == "parameter_values":
        data = (data - MIN_VAL) / (MAX_VAL - MIN_VAL)
    elif key == "cls_tt":
        data = (data - CLS_MEAN) / CLS_STD
    elif key == "ps":
        data = data.flatten()
        data[data < 1e-10] = 1e-10  # avoid log(0) issues
        data = np.log10(data)  # log-transform the power spectrum
        # normalize using precomputed min/max
        data = (data - PS_MIN) / (PS_MAX - PS_MIN)
    else:
        raise ValueError(f"Unknown key '{key}'")
    return data


# worker function for parallel processing
def worker_func(
    i: int,
    key: str,
    files: List[str],
    tensors: Dict[str, MemoryMappedTensor],
    downsample: int,
):

    with h5py.File(files[i], "r") as f:
        arr = f[key][:]
    tensors[key][i] = normalize(torch.from_numpy(arr), key, downsample)


def get_data_loader(
    path: str,
    batch_size: int,
    num_workers: int = 4,
    downsample: int = 1,
    max_sample: int = 1,
    mode: List[str] = ["train", "val"],
    data_type: List = ["ska"],
) -> List[DataLoader]:
    """
    Returns a list DataLoader for the lightcone data. The lengths of the list depends on the `mode` parameter.
    """
    keys = ["parameter_values"]
    if "ska" in data_type:
        keys.append("delta_tb")
    if "planck" in data_type:
        keys.append("cls_tt")
    if "ska_ps" in data_type:
        keys.append("ps")
    dset = LightconeData.from_memmap(
        path,
        num_workers=num_workers,
        downsample=downsample,
        max_sample=max_sample,
        keys=keys,
    )

    dset.data_type = data_type

    total = len(dset)
    train_end = int(0.8 * total)
    val_end = int(0.95 * total)  # 0.8+0.15

    # Create deterministic indices
    train_indices = list(range(0, train_end))
    val_indices = list(range(train_end, val_end))
    test_indices = list(range(val_end, total))

    subset_map: dict[str, torch.utils.data.Dataset] = {
        "train": torch.utils.data.Subset(dset, train_indices),
        "val": torch.utils.data.Subset(dset, val_indices),
        "test": torch.utils.data.Subset(dset, test_indices),
        "all": dset,
    }

    loaders: list[DataLoader] = []
    for m in mode:
        if m not in subset_map:
            logging.warning(f"Unknown mode '{m}', skipping.")
            continue

        ds = subset_map[m]
        logging.info(f"Using {len(ds):,} samples for {m}")

        loaders.append(
            DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(m == "train"),
                num_workers=num_workers,
                pin_memory=True,
                prefetch_factor=(None if num_workers == 0 else 2),
            )
        )

    return loaders


def build_cached_inference_loader(
    full_loader: DataLoader,
    summary_net,
    device,
    cache_file: str,
    *,
    batch_size: int = 256,
    num_workers: int = 4,
    shuffle: bool = True,
    add_tt: bool = True,  # concatenate cls_tt if present
    add_ps: bool = True,  # concatenate power spectrum if present
):
    """
    Returns a DataLoader that yields (features, labels) for the *inference* net.

    The summary-network features (and optional cls_tt and ps) are computed once and
    stored in `cache_file` so subsequent calls are instant.
    """
    cache_path = Path(cache_file)
    logging.info(f"[cache] looking for {cache_file} at {cache_path}")
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        feats, labels = payload["x"], payload["y"]
        logging.info(f"[cache] loaded {len(feats):,} examples from {cache_file}")
        feats = patch_inference_loader(
            full_loader,
            feats,
            payload["order"],
            summary_dim=summary_net.out_dim,
            add_tt=add_tt,
            add_ps=add_ps,
        )

    else:  # ------------------------------------------------------
        logging.info(f"[cache] computing features for {len(full_loader.dataset):,} samples")
        summary_net = summary_net.to(device).eval()
        feats, labels = [], []
        # dataloader might be shuffled, so we need to keep track of the order
        order_seen = []
        with torch.no_grad():
            for i, (x, y) in enumerate(full_loader):
                global_idx = full_loader.dataset.indices[i]
                order_seen.append(global_idx)
                maps = x[0].to(device, non_blocking=True)
                f = summary_net(maps).cpu()
                if add_tt:
                    f = torch.cat([f, x[1]], dim=1)
                if add_ps:
                    f = torch.cat([f, x[-1]], dim=1)

                feats.append(f)
                labels.append(y.cpu())

                if i % 100 == 0:
                    logging.info(f"[cache] processed {i * len(maps):,} samples")

        feats = torch.cat(feats, 0)
        labels = torch.cat(labels, 0)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"x": feats, "y": labels, "order": torch.tensor(order_seen)}, cache_path)
        logging.info(f"[cache] wrote {len(feats):,} examples → {cache_file}")

    # ------------------------------------------------------------------------
    tensor_ds = TensorDataset(feats, labels)
    return DataLoader(
        tensor_ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def patch_inference_loader(
    full_loader: DataLoader,
    feats: torch.Tensor,
    order: torch.Tensor,
    summary_dim: int,
    add_tt: bool = True,
    add_ps: bool = True,
) -> torch.Tensor:
    subset = full_loader.dataset
    base_ds = subset.dataset

    target_dim = summary_dim + (215 if add_tt else 0) + (840 if add_ps else 0)
    if feats.shape[1] < target_dim:
        # output of summary network is always present
        # check if we need to add cls_tt or ps
        if feats.shape[1] == summary_dim:
            logging.info("Add cls_tt and ps to summary features")
            feats = torch.cat([feats, base_ds.cls_tt[order]], dim=1)
            feats = torch.cat([feats, base_ds.ps[order]], dim=1)
        elif feats.shape[1] == summary_dim + 215 and add_ps:
            logging.info("Add power spectrum to summary features")
            feats = torch.cat([feats, base_ds.ps[order]], dim=1)
        elif feats.shape[1] == summary_dim + 840 and add_tt:
            logging.info("Add cls_tt to summary features")
            # split the features into summary and ps, cls is always in the middle
            summary = feats[:, :summary_dim]
            ps = feats[:, summary_dim:]
            feats = torch.cat([summary, base_ds.cls_tt[order], ps], dim=1)
        else:
            logging.warning(f"Unexpected feature shape {feats.shape}, expected {target_dim}")
            raise ValueError("Unexpected feature shape, please check the summary network output.")
    elif feats.shape[1] > target_dim:
        if not add_tt and not add_ps:
            logging.warning("Remove cls_tt and ps from summary features")
            feats = feats[:, :summary_dim]
        elif not add_tt and add_ps:
            logging.warning("Remove cls_tt from summary features")
            ps = feats[:, summary_dim + 215 :]
            feats = torch.cat([feats[:, :summary_dim], ps], dim=1)
        elif add_tt and not add_ps:
            logging.warning("Remove power spectrum from summary features")
            feats = feats[:, : summary_dim + 215]
    else:
        # feats.shape[1] == target_dim, nothing to do
        pass
    return feats


def build_spectra_loader(
    full_loader: DataLoader,
    *,
    batch_size: int = 1024,
    num_workers: int = 4,
    shuffle: bool = True,
):
    """
    Create a DataLoader that yields (spectra, parameter_values).

    Assumes each sample from `raw_dataset` is
        (tt, labels)  or
        (ps, labels)
    """
    spectra = full_loader.dataset[:][0][0]
    label = full_loader.dataset[:][1]

    ds = TensorDataset(spectra, label)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


def get_dataloader_with_summary(
    train_loader: DataLoader,
    val_loader: DataLoader,
    ckpt: str,
    summary_net: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    data_type: List,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    logging.info("Run summary network once or load the cached the results.")
    ckpt_path = Path(ckpt)
    ckpt_dir = ckpt_path.parents[2]
    if os.path.exists(os.path.join(ckpt_dir, "cache")) and not os.path.exists("cache"):
        # copy the cache directory to the new location, allowing existing destination folder
        logging.info(f"Copy cache from {ckpt_dir}")
        shutil.copytree(os.path.join(ckpt_dir, "cache"), "cache", dirs_exist_ok=True)
    train_loader = build_cached_inference_loader(
        train_loader,
        summary_net,
        device,
        cache_file=os.path.join("cache", "train_summary.pt"),
        add_tt=True if "planck" in data_type else False,
        add_ps=True if "ska_ps" in data_type else False,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = build_cached_inference_loader(
        val_loader,
        summary_net,
        device,
        cache_file=os.path.join("cache", "val_summary.pt"),
        add_tt=True if "planck" in data_type else False,
        add_ps=True if "ska_ps" in data_type else False,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


def setup_loader_for_training(
    cfg: DictConfig,
    device: torch.device,
    fix_summary: bool = False,
    summary_net: torch.nn.Module = None,
) -> Tuple[DataLoader, DataLoader]:
    """main function to set up the data loaders for training and validation."""
    data = cfg.data.type
    train_loader, val_loader = get_data_loader(
        cfg.data.path,
        cfg.training.batch_size if not fix_summary else 16,
        num_workers=cfg.training.num_workers,
        downsample=getattr(cfg.data, "downsample", 1),
        max_sample=cfg.data.max_sample,
        data_type=data,
        mode=["train", "val"],
    )
    if fix_summary:
        # if we fix the summary network, we need to run it once on the data
        # or load the cached results
        train_loader, val_loader = get_dataloader_with_summary(
            train_loader,
            val_loader,
            cfg.training.resume_ckpt,
            summary_net=summary_net,
            device=device,
            batch_size=cfg.training.batch_size,
            data_type=data,
            num_workers=cfg.training.num_workers,
        )

    if data == ["planck"] or data == ["ska_ps"]:
        # If planck data is used, we can load the whole data set into RAM.
        logging.info("Loading Spectra data into RAM.")
        train_loader = build_spectra_loader(
            train_loader,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.training.num_workers,
            shuffle=True,
        )
        val_loader = build_spectra_loader(
            val_loader,
            batch_size=cfg.training.batch_size,
            num_workers=cfg.training.num_workers,
            shuffle=False,
        )
    # TODO implement ["planck, ska_ps"] case
    return train_loader, val_loader


def setup_loader_for_testing(
    cfg: DictConfig,
    device: torch.device,
    summary_net: torch.nn.Module = None,
) -> Tuple[DataLoader, DataLoader]:
    """main function to set up the data loader for testing."""
    data = cfg.data.type
    test_loader = get_data_loader(
        cfg.data.path,
        cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        downsample=getattr(cfg.data, "downsample", 1),
        max_sample=cfg.data.max_sample,
        data_type=data,
        mode=["test"],
    )[0]
    if "ska" in data:
        test_loader = build_cached_inference_loader(
            full_loader=test_loader,
            summary_net=summary_net,
            device=device,
            cache_file=os.path.join("cache", "test_summary.pt"),
            shuffle=False,
            add_tt=True if "planck" in data else False,
            add_ps=True if "ska_ps" in data else False,
        )

    return test_loader
