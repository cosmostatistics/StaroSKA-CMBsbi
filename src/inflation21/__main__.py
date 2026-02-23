import hydra
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
import os
import logging

import torch
import torch.nn as nn

from .simulate.simulate import run_simulations
from .train.train import Training
from inflation21.eval.plots import Plotting


def run(cfg: DictConfig) -> None:
    if cfg.mode == "sim":
        run_simulations(cfg.simulation)
    elif cfg.mode == "train":
        Training(cfg).main()
    elif cfg.mode == "eval":
        Plotting(cfg).main()
    elif cfg.mode == "treval":
        best_epoch = Training(cfg).main()
        cfg.evaluation.epoch = int(best_epoch)
        Plotting(cfg).main()
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")


log = logging.getLogger(__name__)
CFG_DIR = Path(__file__).resolve().parents[2] / "conf"
print(f"Configuration directory: {CFG_DIR}")


@hydra.main(config_path=str(CFG_DIR), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.mode == "eval":
        # Load the saved config from the previous training run
        run_dir = HydraConfig.get().runtime.output_dir
        base_dir = os.path.dirname(run_dir)
        print(f"Base directory for evaluation: {base_dir}")
        os.chdir(base_dir)
        config_path = os.path.join(base_dir, ".hydra", "config.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"Configuration file not found: {config_path} \n"
                + "hydra.run.dir should have the format: ,<output_training_dir>/eval"
            )
        loaded_cfg = OmegaConf.load(config_path)
        loaded_cfg.mode = "eval"  # ensure mode is set correctly
        loaded_cfg.evaluation = cfg.evaluation  # override evaluation settings if needed
        run(loaded_cfg)
    else:
        run(cfg)


if __name__ == "__main__":
    main()
