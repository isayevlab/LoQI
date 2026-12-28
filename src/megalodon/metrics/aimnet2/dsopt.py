import torch
import numpy as np
from tqdm.auto import tqdm
from time import perf_counter


@torch.jit.script
class FIRE():
    def __init__(self, M:int, N:int, device:'str'):
        ## default parameters
        self.dt_max = 0.1
        self.Nmin = 5
        self.maxstep = 0.1
        self.finc = 1.2
        self.fdec = 0.8
        self.astart = 0.1
        self.fa = 0.99
        self.dt_start = 0.1

        self.v = torch.zeros(M, N, 3, device=device)
        self.Nsteps = torch.zeros(M, dtype=torch.long, device=device)
        self.dt = torch.full((M,), self.dt_start, device=device)
        self.a = torch.full((M,), self.astart, device=device)

    def __call__(self, forces):
        vf = (forces * self.v).flatten(-2, -1).sum(-1)
        w_vf = vf > 0.0
        if w_vf.all():
            a = self.a.unsqueeze(-1).unsqueeze(-1)
            v = self.v
            f = forces
            v_norm = v.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1)
            f_norm = f.flatten(-2, -1).norm(p=2, dim=-1).clamp(min=1e-12).unsqueeze(-1).unsqueeze(-1)
            self.v = (1.0 - a) * v + a * v_norm * f / f_norm
            w_N = self.Nsteps > self.Nmin
            self.dt[w_N] = (self.dt[w_N] * self.finc).clamp(max=self.dt_max)
            self.a[w_N] *= self.fa
            self.Nsteps += 1
        elif w_vf.any():
            a = self.a[w_vf].unsqueeze(-1).unsqueeze(-1)
            v = self.v[w_vf]
            f = forces[w_vf]
            v_norm = v.flatten(-2, -1).norm(p=2, dim=-1).unsqueeze(-1).unsqueeze(-1)
            f_norm = f.flatten(-2, -1).norm(p=2, dim=-1).clamp(min=1e-12).unsqueeze(-1).unsqueeze(-1)
            self.v[w_vf] = (1.0 - a) * v + a * v_norm * f / f_norm

            w_N = self.Nsteps > self.Nmin
            w_vfN = w_vf & w_N
            self.dt[w_vfN] = (self.dt[w_vfN] * self.finc).clamp(max=self.dt_max)
            self.a[w_vfN] *= self.fa
            self.Nsteps[w_vf] += 1

        w_vf = ~w_vf
        if w_vf.all():
            self.v[:] = 0.0
            self.a[:] = torch.tensor(self.astart, device=self.a.device)
            self.dt[:] *= self.fdec
            self.Nsteps[:] = 0
        elif w_vf.any():
            self.v[w_vf] = torch.tensor(0.0, device=self.v.device)
            self.a[w_vf] = torch.tensor(self.astart, device=self.a.device)
            self.dt[w_vf] *= self.fdec
            self.Nsteps[w_vf] = torch.tensor(0, device=self.v.device)

        dt = self.dt.unsqueeze(-1).unsqueeze(-1)
        self.v += dt * forces
        dr = dt * self.v
        normdr = dr.flatten(-2, -1).norm(p=2, dim=-1).clamp(min=1e-12).unsqueeze(-1).unsqueeze(-1)
        dr *= (self.maxstep / normdr).clamp(max=1.0)
        return dr

    def clean(self, mask) -> bool:
        self.v = self.v[mask]
        self.Nsteps = self.Nsteps[mask]
        self.dt = self.dt[mask]
        self.a = self.a[mask]
        return True

    def extend(self, n: int) -> bool:
        self.v = torch.cat([self.v, torch.zeros(n, self.v.shape[1], self.v.shape[2], dtype=self.v.dtype, device=self.v.device)], dim=0)
        self.Nsteps = torch.cat([self.Nsteps, torch.zeros(n, dtype=self.Nsteps.dtype, device=self.Nsteps.device)], dim=0)
        self.dt = torch.cat([self.dt, torch.full((n, ), self.dt_start, device=self.dt.device)], dim=0)
        self.a = torch.cat([self.a, torch.full((n, ), self.astart, device=self.a.device)], dim=0)
        return True


def group_opt(model, coord, numbers, charge, batchsize=None, fmax=2e-3, max_nstep=5000, device="cuda", return_runtime=False):
    # Always follow the input tensor device (CPU/CUDA) for optimization buffers.
    device = str(coord.device)
    num_converged = 0
    converged_coord = []
    converged_idx = []
    converged_energy = []
    unconverged_coord = []
    unconverged_idx = []
    unconverged_energy = []
    idx = torch.arange(coord.shape[0], device=coord.device)
    runtime = torch.zeros_like(idx, dtype=torch.float32)
    nstep = torch.zeros_like(idx)

    if batchsize is None:
       batchsize = len(numbers)
    act_idx = idx[:batchsize]
    act_i = batchsize
    act_coord = coord[act_idx]
    act_numbers = numbers[act_idx]
    act_charge = charge[act_idx]
    act_runtime = torch.zeros(act_idx.shape[0], device=coord.device)
    act_nstep = torch.zeros(act_idx.shape[0], device=coord.device)

    istep = 0
    opt = FIRE(act_coord.shape[0], act_coord.shape[1], device)
    pbar = tqdm(total=len(coord), leave=True)
    pbar1 = tqdm(total=max_nstep, leave=False)
    _t = perf_counter()
    e = torch.empty(0, device=coord.device, dtype=torch.double)
    f = torch.empty(0, coord.shape[1], 3, device=coord.device, dtype=coord.dtype)
    with torch.no_grad():
      while act_coord.numel() > 0 and max_nstep > 0:
        _need_ext = False

        with torch.enable_grad():
          act_coord = act_coord.detach().requires_grad_(True)
          d = dict(coord=act_coord, numbers=act_numbers, charge=act_charge)
          dout = model(d)
          e = dout['energy']
          if 'forces' in dout:
              f = dout['forces']
          else:
              f = - torch.autograd.grad([e.sum()], [act_coord], retain_graph=False)[0]

        if istep > 0 and istep % 10 == 0:
          _t1 = perf_counter()
          act_runtime += (_t1 - _t) / max(act_runtime.shape[0], 1)
          _t = _t1
          act_nstep += 10
          valid_atom_mask = (act_numbers != 0).unsqueeze(-1)
          _fmax = (f * valid_atom_mask).norm(dim=-1).max(dim=-1)[0]
          w_conv = _fmax < fmax
          if w_conv.any():
            pbar.update(w_conv.sum().item())
            num_converged += w_conv.sum().item()
            converged_coord.append(act_coord[w_conv].detach())
            converged_idx.append(act_idx[w_conv])
            converged_energy.append(e[w_conv].detach())
            nstep[act_idx[w_conv]] = act_nstep[w_conv].long()
            runtime[act_idx[w_conv]] = act_runtime[w_conv]

            nw = ~w_conv
            act_idx = act_idx[nw]
            act_coord = act_coord[nw]
            act_numbers = act_numbers[nw]
            act_charge = act_charge[nw]
            act_runtime = act_runtime[nw]
            act_nstep = act_nstep[nw]
            f = f[nw]
            e = e[nw]
            opt.clean(nw)
            _need_ext = act_i < coord.shape[0]

          w_max = act_nstep >= max_nstep
          if w_max.any():
            nw = ~w_max
            unconverged_coord.append(act_coord[w_max].detach())
            unconverged_idx.append(act_idx[w_max])
            unconverged_energy.append(e[w_max].detach())
            nstep[act_idx[w_max]] = act_nstep[w_max].long()
            runtime[act_idx[w_max]] = act_runtime[w_max]
            act_idx = act_idx[nw]
            act_coord = act_coord[nw]
            act_numbers = act_numbers[nw]
            act_charge = act_charge[nw]
            act_runtime = act_runtime[nw]
            act_nstep = act_nstep[nw]
            f = f[nw]
            e = e[nw]
            opt.clean(nw)
            _need_ext = act_i < coord.shape[0]
        elif act_nstep.numel() > 0 and (act_nstep >= max_nstep).any():
          w_max = act_nstep >= max_nstep
          nw = ~w_max
          unconverged_coord.append(act_coord[w_max].detach())
          unconverged_idx.append(act_idx[w_max])
          unconverged_energy.append(e[w_max].detach())
          nstep[act_idx[w_max]] = act_nstep[w_max].long()
          runtime[act_idx[w_max]] = act_runtime[w_max]
          act_idx = act_idx[nw]
          act_coord = act_coord[nw]
          act_numbers = act_numbers[nw]
          act_charge = act_charge[nw]
          act_runtime = act_runtime[nw]
          act_nstep = act_nstep[nw]
          f = f[nw]
          e = e[nw]
          opt.clean(nw)
          _need_ext = act_i < coord.shape[0]

        istep += 1

        assert act_coord.shape[0] == opt.v.shape[0]
        if act_coord.numel() > 0:
            act_coord = act_coord.detach() + opt(f)

        if _need_ext and act_i < coord.shape[0]:
            _n_add = min(batchsize - act_idx.shape[0], coord.shape[0] - act_i)
            if _n_add > 0:
                act_idx = torch.cat([act_idx, idx[act_i:act_i+_n_add]], dim=0)
                _n1 = act_coord.shape[0]
                act_coord = torch.cat([act_coord, coord[act_i:act_i+_n_add]], dim=0)
                act_numbers = torch.cat([act_numbers, numbers[act_i:act_i+_n_add]], dim=0)
                act_charge = torch.cat([act_charge, charge[act_i:act_i+_n_add]], dim=0)
                act_runtime = torch.cat([
                    act_runtime,
                    torch.zeros(_n_add, device=act_runtime.device),
                ], dim=0)
                act_nstep = torch.cat([
                    act_nstep,
                    torch.zeros(_n_add, device=act_nstep.device),
                ], dim=0)
                act_i += _n_add
                opt.extend(act_coord.shape[0] - _n1)

        if istep <= max_nstep:
            pbar1.update(1)

        if act_coord.numel() == 0:
            break
        if act_i >= coord.shape[0] and act_nstep.numel() > 0 and (act_nstep >= max_nstep).all():
            break

    pbar.close()
    pbar1.close()
    converged = torch.zeros_like(charge)
    res_coord = torch.zeros_like(coord)
    res_forces = torch.zeros_like(coord)
    res_energy = torch.zeros_like(charge, dtype=torch.double)
    if len(converged_idx) > 0:
        opt_coord = torch.cat(converged_coord, dim=0)
        opt_idx = torch.cat(converged_idx, dim=0)
        opt_energy = torch.cat(converged_energy)

        converged[opt_idx] = 1
        res_coord[opt_idx] = opt_coord
        res_energy[opt_idx] = opt_energy
        res_forces[opt_idx] = fmax/1.73205
    if act_idx.numel() > 0:
        res_coord[act_idx] = act_coord.detach()
        if e.shape[0] == act_idx.shape[0]:
            res_energy[act_idx] = e.detach()
        if f.shape[0] == act_idx.shape[0]:
            res_forces[act_idx] = f.detach()
        nstep[act_idx] = act_nstep.long()

    if len(unconverged_idx) > 0:
        opt_coord = torch.cat(unconverged_coord, dim=0)
        opt_idx = torch.cat(unconverged_idx, dim=0)
        opt_energy = torch.cat(unconverged_energy)

        res_coord[opt_idx] = opt_coord
        res_energy[opt_idx] = opt_energy
        res_forces[opt_idx] = -fmax/1.73205

    if return_runtime:
        return converged, res_coord, res_energy, res_forces, nstep, runtime
    return converged, res_coord, res_energy, res_forces, nstep
