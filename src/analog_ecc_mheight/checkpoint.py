# src/analog_ecc_mheight/checkpoint.py
import os
import pickle
from datetime import datetime
from typing import Any, Dict


class CheckpointManager:
    """
    Helper class to save and load algorithm checkpoints.
    """

    def __init__(self, checkpoint_dir: str = "checkpoints") -> None:
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _make_checkpoint_path(self, prefix: str, iteration: int) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"{prefix}iter{iteration}_{ts}.pkl"
        return os.path.join(self.checkpoint_dir, fname)

    def save_checkpoint(
        self,
        generator_params: Dict[str, Any],
        S: Any,
        iteration: int,
        rng_state: Dict[str, Any],
        prefix: str = "",
    ) -> str:
        """
        Save algorithm state to a checkpoint file.

        Args:
            generator_params: dict of parameters (k, n, m, etc.)
            S: matrices (single matrix or list of matrices)
            iteration: current iteration index
            rng_state: np.random.Generator.bit_generator.state
            prefix: filename prefix

        Returns:
            Full path to saved checkpoint.
        """
        path = self._make_checkpoint_path(prefix or "checkpoint_", iteration)
        data = {
            "generator_params": generator_params,
            "matrices": S,
            "iteration": iteration,
            "rng_state": rng_state,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[CheckpointManager] Saved checkpoint: {path}")
        return path

    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load algorithm state from a checkpoint file.
        """
        with open(checkpoint_path, "rb") as f:
            data = pickle.load(f)
        print(f"[CheckpointManager] Loaded checkpoint: {checkpoint_path}")
        return data
