"""Coordinate inference operations that change process-wide PyTorch and RDKit state."""

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock

from rdkit import Chem

# Sampling can load a checkpoint under the same lock. AIMNet2 temporarily
# changes global TF32 settings and must not overlap sampling or another call.
inference_lock = RLock()


@contextmanager
def legacy_stereo_perception(enabled: bool = True) -> Iterator[None]:
    """Use the RDKit stereo perception expected by the checkpoints.

    Restore the previous setting when the context exits.
    """
    with inference_lock:
        previous = Chem.GetUseLegacyStereoPerception()
        Chem.SetUseLegacyStereoPerception(enabled)
        try:
            yield
        finally:
            Chem.SetUseLegacyStereoPerception(previous)
