import os
from pathlib import Path
import sys

import hydra
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@hydra.main(version_base="1.2", config_path="../configs", config_name="default")
def main(hydra_cfg):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    print(f"[Rank {local_rank}] Using device: {torch.cuda.current_device()}")
    trainer = hydra.utils.get_class(hydra_cfg.trainer)(hydra_cfg)
    trainer.train()


if __name__ == "__main__":
    main()
