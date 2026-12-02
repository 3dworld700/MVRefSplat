"""Separate entry point: does not import or modify existing trainer registry."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / 'third_party' / 'vggt-omega'))

import hydra
from trainers.pi3_omega_gaussian_trainer import Pi3OmegaGaussianTrainer


@hydra.main(version_base='1.2', config_path='../configs', config_name='pi3_omega_gaussian_re10k_scannet_frozen')
def main(cfg):
    Pi3OmegaGaussianTrainer(cfg).train()


if __name__ == '__main__':
    main()
