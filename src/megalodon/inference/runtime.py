"""Coordinate inference operations that change process-wide PyTorch and RDKit state."""

from threading import RLock

# Sampling can load a checkpoint under the same lock. AIMNet2 temporarily
# changes global TF32 settings and must not overlap sampling or another call.
inference_lock = RLock()
