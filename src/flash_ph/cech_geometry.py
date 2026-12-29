"""Ball predicates and the diameter-to-radius conversion shared by Čech H1 and H2."""
from __future__ import annotations

import torch
from torch import Tensor
import triton

from flash_ph.kernels import late as late_kernels


def radius(square: Tensor) -> Tensor:
    """Convert squared ball diameters to the float32 radii returned in diagrams."""
    return (square.sqrt() / 2).float()


def margin(d: int) -> float:
    """Relative margin of "clearly" inside or obtuse, by float64 squares of d coordinates.

    It is 64 times their error. A simplex within it is kept, which only costs time.
    """
    return (d + 8) * 2.0 ** -47


def ball_values(*sides: Tensor) -> Tensor:
    """Squared ball diameters of triangles from squared sides, the longest one first."""
    out = torch.empty_like(sides[0])
    if len(out):
        late_kernels.ball_values[(triton.cdiv(len(out), 128),)](
            *(side.contiguous() for side in sides), out, len(out), BLOCK=128,
            enable_fp_fusion=False)
    return out
