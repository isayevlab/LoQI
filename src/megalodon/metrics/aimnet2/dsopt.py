"""Batched FIRE minimization with independent trajectories and queue refill."""

import math
from numbers import Integral, Real
from time import perf_counter

import torch


def validate_fire_options(fmax, max_nstep, batchsize):
    """Validate options before building the potential or allocating optimizer state."""
    if isinstance(fmax, bool) or not isinstance(fmax, Real) or not math.isfinite(fmax) or fmax <= 0:
        raise ValueError("fmax must be finite and positive.")
    for name, value in (("max_nstep", max_nstep), ("batch_size", batchsize)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")


class FIRE:
    def __init__(self, M: int, N: int, device: str, dtype=torch.float32):
        self.dt_max = 0.1
        self.Nmin = 5
        self.maxstep = 0.1
        self.finc = 1.2
        self.fdec = 0.8
        self.astart = 0.1
        self.fa = 0.99
        self.dt_start = 0.1

        self.v = torch.zeros(M, N, 3, device=device, dtype=dtype)
        self.Nsteps = torch.zeros(M, dtype=torch.long, device=device)
        self.dt = self.v.new_full((M,), self.dt_start)
        self.a = self.v.new_full((M,), self.astart)

    def __call__(self, forces):
        positive = (forces * self.v).sum(dim=(1, 2)) > 0
        accelerate = positive & (self.Nsteps > self.Nmin)
        v_norm = self.v.norm(dim=(1, 2), keepdim=True)
        f_norm = forces.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        a = self.a[:, None, None]
        mixed = (1.0 - a) * self.v + a * v_norm * forces / f_norm
        self.v = torch.where(positive[:, None, None], mixed, 0.0)
        self.dt = torch.where(accelerate, (self.dt * self.finc).clamp_max(self.dt_max), self.dt)
        self.dt = torch.where(positive, self.dt, self.dt * self.fdec)
        self.a = torch.where(accelerate, self.a * self.fa, self.a)
        self.a = torch.where(positive, self.a, self.astart)
        self.Nsteps = torch.where(positive, self.Nsteps + 1, 0)

        dt = self.dt[:, None, None]
        self.v += dt * forces
        dr = dt * self.v
        norm = dr.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        return dr * (self.maxstep / norm).clamp_max(1.0)

    def clean(self, mask) -> bool:
        self.v = self.v[mask]
        self.Nsteps = self.Nsteps[mask]
        self.dt = self.dt[mask]
        self.a = self.a[mask]
        return True

    def extend(self, n: int) -> bool:
        self.v = torch.cat([self.v, self.v.new_zeros(n, *self.v.shape[1:])])
        self.Nsteps = torch.cat([self.Nsteps, self.Nsteps.new_zeros(n)])
        self.dt = torch.cat([self.dt, self.dt.new_full((n,), self.dt_start)])
        self.a = torch.cat([self.a, self.a.new_full((n,), self.astart)])
        return True


@torch.inference_mode(False)
@torch.no_grad()
def group_opt(
    model, coord, numbers, charge, batchsize=None, fmax=2e-3, max_nstep=5000, device="cuda", return_runtime=False
):
    """Minimize each structure for at most max_nstep FIRE updates.

    Evaluate the initial and each updated geometry, including the final step.
    The returned coordinates, energies (eV), forces (eV/Å) and convergence
    flags all refer to that same terminal evaluation. Invalid rows receive
    NaN energy and are removed from the active set without affecting others.
    """
    device = coord.device
    count = len(coord)
    if batchsize is None:
        batchsize = max(1, count)
    validate_fire_options(fmax, max_nstep, batchsize)
    indices = torch.arange(count, device=device)
    active = indices[:batchsize]
    next_idx = len(active)
    opt = FIRE(len(active), coord.shape[1], device, dtype=coord.dtype)

    positions = coord.detach().clone()
    energies = torch.full((count,), torch.nan, device=device, dtype=torch.double)
    final_forces = torch.zeros_like(positions)
    steps = torch.zeros_like(indices)
    converged = torch.zeros_like(indices)
    runtime = torch.zeros(count, device=device, dtype=torch.float32)

    while active.numel():
        if return_runtime:
            start = perf_counter()
        z = numbers[active]
        x = positions[active].requires_grad_(True)
        with torch.enable_grad():
            out = model({"coord": x, "numbers": z, "charge": charge[active]})
            e = out["energy"]
            f = out["forces"] if "forces" in out else -torch.autograd.grad(e.sum(), x)[0]
        e = e.detach().double().reshape(-1)
        f = f.detach().to(coord.dtype).masked_fill((z == 0).unsqueeze(-1), 0)
        peak = f.norm(dim=-1).amax(dim=1)
        finite = torch.isfinite(e) & torch.isfinite(peak) & torch.isfinite(x).all(dim=(1, 2))
        success = finite & (peak < fmax)
        done = ~finite | success | (steps[active] >= max_nstep)
        any_done = bool(done.any())
        if return_runtime:
            runtime[active] += (perf_counter() - start) / len(active)

        if any_done:
            finished = active[done]
            energies[finished] = e.masked_fill(~finite, torch.nan)[done]
            final_forces[finished] = f[done]
            converged[finished] = success[done].long()
            keep = ~done
            active = active[keep]
            f = f[keep]
            opt.clean(keep)

        if active.numel():
            positions[active] += opt(f)
            steps[active] += 1

        # Newly queued rows must be evaluated once before their first update.
        if any_done and next_idx < count:
            incoming = indices[next_idx : next_idx + batchsize - len(active)]
            opt.extend(len(incoming))
            next_idx += len(incoming)
            active = torch.cat([active, incoming])

    result = converged, positions, energies, final_forces, steps
    return (*result, runtime) if return_runtime else result
