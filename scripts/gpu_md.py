###########################################################################################
# GPU-resident geometry minimization and velocity-Verlet/Langevin/
# NPT-Berendsen/NPT-Langevin-piston MD for MACE models -- including the
# MACEXDMDispersion combined potential (short-range MACE-PBE0 energy +
# MACE-XDM dispersion correction).
#
# Runs directly against a loaded `torch.nn.Module` -- no ASE `Atoms`,
# `Calculator` or `Dynamics` classes are used anywhere in this file. Atomic
# positions, velocities, forces, cell and the neighbor list(s) all live as
# `torch` tensors on the target device (CPU or CUDA) for the whole
# trajectory; the only place we ever touch the CPU is the periodic
# neighbor-list rebuild (which needs numpy for `matscipy`, the same backend
# MACE's own ASE calculator uses under the hood) and the occasional logging
# line.
#
# This is a straight port of the same-named script in ACEsuit/mace's
# `scripts/gpu_md.py`, extended so `System` also accepts a `MACEXDMDispersion`
# module (see `mace.modules.xdm_combined`) in place of a plain MACE model.
# That requires `node_attrs` to be built from the XDM sub-model's element
# table, since `MACEXDMDispersion.forward` re-derives the short-range model's
# own one-hot encoding internally; it also requires a second, larger-cutoff
# neighbor list (`System._disp_edge_index`/`_disp_shifts`) for the dispersion
# sum under periodic boundary conditions, since XDM's dispersion range (e.g.
# 14 A) usually exceeds the short-range/XDM models' own message-passing
# cutoff -- see `build_xdm_atomic_data`/`XDMDispersionEnergy` for the
# periodic pair-finding this feeds. Stress/virial (`compute_stress=True`)
# works for both plain MACE models and the combined potential, for any
# periodic (`pbc`) structure; `npt_berendsen`/`npt_langevin_piston` below
# additionally require a cubic (orthorhombic-diagonal) cell. The two NPT
# integrators trade off differently: `npt_berendsen` deterministically
# relaxes toward the target pressure (simple, always stable, but not the
# correct NPT ensemble); `npt_langevin_piston` (NAMD's "Langevin piston",
# Feller et al. 1995) is a proper extended-system stochastic barostat that
# samples pressure fluctuations around the target, at the cost of two more
# parameters (piston mass/friction) that need to be reasonably matched to
# the system.
#
# Usage:
#   python scripts/gpu_md.py --model mace-pbe0_0_s2.model --device cuda
#   python scripts/gpu_md.py --model mace-pbe0_0_s2.model --xdm-model xdm_element.model --xyz start.xyz --device cuda
###########################################################################################

from __future__ import annotations

import argparse
import re
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from mace.data.neighborhood import get_neighborhood
from mace.tools.torch_tools import to_one_hot
from mace.tools.utils import AtomicNumberTable, atomic_numbers_to_indices

# ---------------------------------------------------------------------------
# Unit system: eV (energy), Angstrom (length), amu (mass), fs (time).
# The conversion factors below are derived from SI/CODATA constants so that
# `F = m * a` and `E_kin = 1/2 m v^2` hold in this unit system, exactly like
# ASE's internal units -- but computed here from scratch so nothing in this
# file depends on ASE.
# ---------------------------------------------------------------------------
_EV_J = 1.602176634e-19  # J per eV
_AMU_KG = 1.66053906660e-27  # kg per amu
_ANGSTROM_M = 1.0e-10  # m per Angstrom
_FS_S = 1.0e-15  # s per fs

# a [Angstrom / fs^2] = ACC_FACTOR * F [eV / Angstrom] / m [amu]
ACC_FACTOR = (_EV_J / _ANGSTROM_M / _AMU_KG) * (_FS_S**2) / _ANGSTROM_M
# E_kin [eV] = 0.5 * KE_FACTOR * sum(m [amu] * v [Angstrom/fs]^2)
KE_FACTOR = (_AMU_KG * _ANGSTROM_M**2 / _FS_S**2) / _EV_J
KB_EV = 8.617333262e-5  # Boltzmann constant, eV / K
_BAR_PA = 1.0e5  # Pa per bar
# P [eV/Angstrom^3] = BAR_TO_EV_A3 * P [bar]
BAR_TO_EV_A3 = _BAR_PA * _ANGSTROM_M**3 / _EV_J

# Standard atomic weights, indexed by atomic number Z (index 0 unused).
ATOMIC_MASSES = [0.0] + [
    1.008, 4.002602, 6.94, 9.012183, 10.81, 12.011, 14.007, 15.999,
    18.998403, 20.1797, 22.989769, 24.305, 26.981538, 28.085, 30.973762, 32.06,
    35.45, 39.948, 39.0983, 40.078, 44.955908, 47.867, 50.9415, 51.9961,
    54.938044, 55.845, 58.933194, 58.6934, 63.546, 65.38, 69.723, 72.63,
    74.921595, 78.971, 79.904, 83.798, 85.4678, 87.62, 88.90584, 91.224,
    92.90637, 95.95, 97.90721, 101.07, 102.9055, 106.42, 107.8682, 112.414,
    114.818, 118.71, 121.76, 127.6, 126.90447, 131.293, 132.905452, 137.327,
    138.90547, 140.116, 140.90766, 144.242, 144.91276, 150.36, 151.964, 157.25,
    158.92535, 162.5, 164.93033, 167.259, 168.93422, 173.054, 174.9668, 178.49,
    180.94788, 183.84, 186.207, 190.23, 192.217, 195.084, 196.966569, 200.592,
    204.38, 207.2, 208.9804, 208.98243, 209.98715, 222.01758, 223.01974, 226.02541,
    227.02775, 232.0377, 231.03588, 238.02891, 237.04817, 244.06421, 243.06138, 247.07035,
    247.07031, 251.07959, 252.083, 257.09511, 258.09843, 259.101, 262.11,
]

CHEMICAL_SYMBOLS = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr",
]
SYMBOL_TO_Z = {s: z for z, s in enumerate(CHEMICAL_SYMBOLS)}


def symbols_to_atomic_numbers(symbols: Sequence[str]) -> np.ndarray:
    return np.array([SYMBOL_TO_Z[s] for s in symbols], dtype=np.int64)


# ---------------------------------------------------------------------------
# Minimal extended-XYZ reader (no ASE). Supports a `Lattice="..."` key in the
# comment line for periodic cells; falls back to an isolated (non-periodic)
# system otherwise.
# ---------------------------------------------------------------------------
def read_xyz(path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.readlines()
    n_atoms = int(lines[0].split()[0])
    comment = lines[1]
    cell = None
    match = re.search(r'Lattice="([^"]+)"', comment)
    if match:
        cell = np.array([float(x) for x in match.group(1).split()]).reshape(3, 3)
    symbols: List[str] = []
    positions = np.zeros((n_atoms, 3))
    for i in range(n_atoms):
        parts = lines[2 + i].split()
        symbols.append(parts[0])
        positions[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    atomic_numbers = symbols_to_atomic_numbers(symbols)
    return atomic_numbers, positions, cell


def demo_structure() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3x3x3 conventional FCC copper supercell, built without ASE."""
    a = 3.6149  # Cu lattice constant, Angstrom
    basis = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]]
    )
    reps = 3
    cells = np.array(
        [(i, j, k) for i in range(reps) for j in range(reps) for k in range(reps)]
    )
    frac = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) / reps
    cell = np.eye(3) * a * reps
    positions = frac @ cell
    atomic_numbers = np.full(positions.shape[0], SYMBOL_TO_Z["Cu"], dtype=np.int64)
    return atomic_numbers, positions, cell


# ---------------------------------------------------------------------------
# GPU-resident atomic system wrapping a MACE model (or a MACEXDMDispersion
# combined potential).
# ---------------------------------------------------------------------------
class System:
    """Holds state (positions, cell, neighbor list) for one structure and
    evaluates energy/forces with a MACE model, staying on `device` between
    calls. The neighbor list is rebuilt with a Verlet skin so it doesn't need
    to be recomputed every step.

    `model` may be either a plain MACE energy model, or a
    `mace.modules.MACEXDMDispersion` combined potential (short-range MACE +
    XDM dispersion). The latter is detected by duck-typing on `xdm_model`;
    when present, `node_attrs`/`r_max` are taken from that sub-model's own
    element table (`MACEXDMDispersion.forward` re-derives the short-range
    model's one-hot encoding internally, and expects the top-level
    `node_attrs` to be keyed to the XDM sub-model's table). Under PBC
    (`any(pbc)`), a second periodic neighbor list is also built at
    `dispersion_cutoff + skin`, feeding the dispersion sum's own (longer-
    range) minimum-image pairs. `compute_stress` (`energy_forces`) works for
    both plain and combined models, but requires a periodic cell -- it is
    undefined (and raises) for a finite, non-periodic structure.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        atomic_numbers: np.ndarray,
        positions: np.ndarray,
        cell: Optional[np.ndarray] = None,
        pbc: Tuple[bool, bool, bool] = (False, False, False),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        skin: float = 2.0,
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.model_dtype = next(model.parameters()).dtype
        self.is_combined = hasattr(model, "xdm_model")
        z_source = self.model.xdm_model if self.is_combined else self.model
        self.r_max = float(z_source.r_max.item())
        self.dispersion_cutoff = (
            float(self.model.dispersion_energy.cutoff.item()) if self.is_combined else None
        )
        self.skin = skin
        self.pbc = tuple(bool(p) for p in pbc)

        z_table = AtomicNumberTable(z_source.atomic_numbers.tolist())
        indices = atomic_numbers_to_indices(atomic_numbers, z_table=z_table)
        node_indices = torch.tensor(indices, dtype=torch.long, device=self.device).unsqueeze(-1)
        self.node_attrs = to_one_hot(node_indices, num_classes=len(z_table)).to(
            self.model_dtype
        )

        self.n_atoms = len(atomic_numbers)
        self.atomic_numbers = atomic_numbers
        self.masses = torch.tensor(
            [ATOMIC_MASSES[z] for z in atomic_numbers],
            dtype=torch.float64,
            device=self.device,
        )

        # Physics state kept in float64 regardless of the model's compute dtype.
        self.positions = torch.tensor(positions, dtype=torch.float64, device=self.device)
        self.cell = torch.tensor(
            cell if cell is not None else np.zeros((3, 3)),
            dtype=torch.float64,
            device=self.device,
        )
        self.velocities = torch.zeros_like(self.positions)

        self.batch = torch.zeros(self.n_atoms, dtype=torch.long, device=self.device)
        self.ptr = torch.tensor([0, self.n_atoms], dtype=torch.long, device=self.device)
        self.head = torch.zeros(1, dtype=torch.long, device=self.device)

        self._edge_index: Optional[torch.Tensor] = None
        self._shifts: Optional[torch.Tensor] = None
        self._unit_shifts: Optional[torch.Tensor] = None
        self._disp_edge_index: Optional[torch.Tensor] = None
        self._disp_shifts: Optional[torch.Tensor] = None
        self._disp_unit_shifts: Optional[torch.Tensor] = None
        self._ref_positions: Optional[torch.Tensor] = None
        self.rebuild_neighbors()

    def rebuild_neighbors(self) -> None:
        """Recompute the neighbor list(s) (cutoff = r_max + skin, and --
        for the combined macepbe0+macexdm potential -- a second one at
        dispersion_cutoff + skin) on CPU via matscipy and upload them back
        to `device`. This is the only point in the whole minimize/MD loop
        that syncs GPU -> CPU."""
        pos_np = self.positions.detach().cpu().numpy()
        cell_np = self.cell.detach().cpu().numpy()
        edge_index, shifts, unit_shifts, _ = get_neighborhood(
            positions=pos_np,
            cutoff=self.r_max + self.skin,
            pbc=self.pbc,
            cell=cell_np.copy(),
        )
        self._edge_index = torch.tensor(edge_index, dtype=torch.long, device=self.device)
        self._shifts = torch.tensor(shifts, dtype=torch.float64, device=self.device)
        self._unit_shifts = torch.tensor(
            unit_shifts, dtype=torch.float64, device=self.device
        )

        if self.is_combined and any(self.pbc):
            disp_edge_index, disp_shifts, disp_unit_shifts, _ = get_neighborhood(
                positions=pos_np,
                cutoff=self.dispersion_cutoff + self.skin,
                pbc=self.pbc,
                cell=cell_np.copy(),
            )
            self._disp_edge_index = torch.tensor(
                disp_edge_index, dtype=torch.long, device=self.device
            )
            self._disp_shifts = torch.tensor(
                disp_shifts, dtype=torch.float64, device=self.device
            )
            self._disp_unit_shifts = torch.tensor(
                disp_unit_shifts, dtype=torch.float64, device=self.device
            )

        self._ref_positions = self.positions.clone()

    def maybe_rebuild_neighbors(self) -> bool:
        """Verlet-list skin check: rebuild once any atom could plausibly have
        entered/left another atom's cutoff shell, i.e. when twice the largest
        displacement since the last build exceeds the skin distance."""
        disp = (self.positions - self._ref_positions).norm(dim=-1).max()
        if 2.0 * disp.item() > self.skin:
            self.rebuild_neighbors()
            return True
        return False

    def energy_forces(self, compute_stress: bool = False) -> Tuple[float, torch.Tensor, Optional[torch.Tensor]]:
        """Evaluate the model at the current positions. Returns
        (energy [eV], forces [n_atoms, 3] in eV/Angstrom, stress or None),
        all as float64 tensors detached from the autograd graph."""
        if compute_stress and not any(self.pbc):
            raise ValueError(
                "compute_stress requires a periodic cell (pbc all False here); "
                "stress/virial is undefined for a finite, non-periodic system."
            )
        positions = self.positions.detach().clone().to(self.model_dtype)
        cell = self.cell.detach().clone().to(self.model_dtype).unsqueeze(0)
        data = {
            "positions": positions,
            "node_attrs": self.node_attrs,
            "edge_index": self._edge_index,
            "shifts": self._shifts.to(self.model_dtype),
            "unit_shifts": self._unit_shifts.to(self.model_dtype),
            "cell": cell,
            "batch": self.batch,
            "ptr": self.ptr,
            "head": self.head,
        }
        if self.is_combined and self._disp_edge_index is not None:
            data["disp_edge_index"] = self._disp_edge_index
            data["disp_shifts"] = self._disp_shifts.to(self.model_dtype)
            data["disp_unit_shifts"] = self._disp_unit_shifts.to(self.model_dtype)
        out = self.model(
            data,
            training=False,
            compute_force=True,
            compute_stress=compute_stress,
        )
        stress = (
            out["stress"].detach().to(torch.float64)
            if compute_stress and out.get("stress") is not None
            else None
        )
        energy = float(out["energy"].detach().item())
        forces = out["forces"].detach().to(torch.float64)
        return energy, forces, stress

    def accelerations(self, forces: torch.Tensor) -> torch.Tensor:
        return ACC_FACTOR * forces / self.masses.unsqueeze(-1)

    def kinetic_energy(self) -> float:
        return 0.5 * KE_FACTOR * float((self.masses.unsqueeze(-1) * self.velocities**2).sum().item())

    def temperature(self) -> float:
        ndof = max(3 * self.n_atoms - 3, 1)
        return 2.0 * self.kinetic_energy() / (ndof * KB_EV)

    def volume(self) -> float:
        return float(torch.linalg.det(self.cell).abs().item())

    def pressure(self, stress: torch.Tensor) -> float:
        """Instantaneous scalar pressure [eV/Angstrom^3] from the model's
        configurational stress (``stress`` convention: sigma = (1/V) dE/d(strain),
        unnegated -- see ``mace.modules.utils.compute_forces_virials``) plus the
        ideal-gas kinetic contribution, i.e. the standard virial-theorem
        pressure P = 2*E_kin/(3V) - trace(stress)/3."""
        volume = self.volume()
        configurational = -float(torch.diagonal(stress.view(3, 3)).sum().item()) / 3.0
        kinetic = 2.0 * self.kinetic_energy() / (3.0 * volume)
        return kinetic + configurational


# ---------------------------------------------------------------------------
# FIRE minimizer (Bitzek et al., PRL 97, 170201 (2006)), operating purely on
# `system`'s torch tensors.
# ---------------------------------------------------------------------------
def minimize_fire(
    system: System,
    fmax: float = 0.05,
    steps: int = 500,
    dt_start: float = 0.1,
    dt_max: float = 1.0,
    n_min: int = 5,
    f_inc: float = 1.1,
    f_dec: float = 0.5,
    alpha_start: float = 0.1,
    f_alpha: float = 0.99,
    callback: Optional[Callable[[int, float, float], None]] = None,
) -> float:
    dt = dt_start
    alpha = alpha_start
    n_pos = 0
    velocities = torch.zeros_like(system.positions)

    energy, forces, _ = system.energy_forces()
    for step in range(steps):
        fmax_now = forces.abs().max().item()
        if callback is not None:
            callback(step, energy, fmax_now)
        if fmax_now < fmax:
            break

        power = float((forces * velocities).sum().item())
        if power > 0.0:
            speed = velocities.norm(dim=-1, keepdim=True)
            fhat = forces / forces.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            velocities = (1.0 - alpha) * velocities + alpha * speed * fhat
            n_pos += 1
            if n_pos > n_min:
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
        else:
            velocities.zero_()
            n_pos = 0
            dt *= f_dec
            alpha = alpha_start

        velocities = velocities + dt * system.accelerations(forces)
        system.positions = system.positions + dt * velocities

        system.maybe_rebuild_neighbors()
        energy, forces, _ = system.energy_forces()

    return energy


# ---------------------------------------------------------------------------
# Velocity-Verlet NVE integrator.
# ---------------------------------------------------------------------------
def init_maxwell_boltzmann(system: System, temperature_K: float, seed: Optional[int] = None) -> None:
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    std = torch.sqrt(KB_EV * temperature_K / system.masses / KE_FACTOR).unsqueeze(-1)
    noise = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
    velocities = std * noise
    # Remove center-of-mass momentum.
    com_v = (system.masses.unsqueeze(-1) * velocities).sum(dim=0) / system.masses.sum()
    velocities = velocities - com_v
    # Rescale to the exact target temperature.
    system.velocities = velocities
    current_t = system.temperature()
    if current_t > 0:
        system.velocities *= (temperature_K / current_t) ** 0.5


def velocity_verlet(
    system: System,
    dt_fs: float,
    n_steps: int,
    callback: Optional[Callable[[int, float, float, float], None]] = None,
) -> None:
    energy, forces, _ = system.energy_forces()
    accel = system.accelerations(forces)

    for step in range(n_steps):
        if callback is not None:
            e_kin = system.kinetic_energy()
            callback(step, energy, e_kin, system.temperature())

        system.velocities = system.velocities + 0.5 * dt_fs * accel
        system.positions = system.positions + dt_fs * system.velocities

        system.maybe_rebuild_neighbors()
        energy, forces, _ = system.energy_forces()
        accel = system.accelerations(forces)

        system.velocities = system.velocities + 0.5 * dt_fs * accel


# ---------------------------------------------------------------------------
# Langevin NVT integrator, following ase.md.langevin.Langevin (itself Eq. 23
# of Vanden-Eijnden & Ciccotti, Chem. Phys. Lett. 429, 310 (2006)), adapted
# to run purely on `system`'s torch tensors. ASE's coefficients are derived
# in a unit system where energy/mass is directly velocity^2 and force/mass is
# directly acceleration; here those two conversions are made explicit via
# `KE_FACTOR` and `ACC_FACTOR` (see the unit-system block at the top of this
# file) everywhere ASE relies on them implicitly.
# ---------------------------------------------------------------------------
def langevin(
    system: System,
    dt_fs: float,
    n_steps: int,
    temperature_K: float,
    friction: float,
    fixcm: bool = True,
    seed: Optional[int] = None,
    callback: Optional[Callable[[int, float, float, float], None]] = None,
) -> None:
    """Langevin (NVT) integrator.

    `friction` is the friction coefficient in 1/fs (matching this file's
    fs-based time unit -- pass e.g. `0.01` for a relaxation time of 100 fs).
    `fixcm`, if True, corrects the per-step random position/velocity kicks so
    they carry zero net momentum and zero net center-of-mass displacement, as
    in ASE's `Langevin(..., fixcm=True)`.
    """
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    masses = system.masses.unsqueeze(-1)
    temp = KB_EV * temperature_K
    sigma = torch.sqrt(2.0 * friction * temp / (masses * KE_FACTOR))

    c1 = dt_fs / 2.0 - dt_fs**2 * friction / 8.0
    c2 = dt_fs * friction / 2.0 - dt_fs**2 * friction**2 / 8.0
    c3 = np.sqrt(dt_fs) * sigma / 2.0 - dt_fs**1.5 * friction * sigma / 8.0
    c5 = dt_fs**1.5 * sigma / (2.0 * np.sqrt(3.0))
    c4 = friction / 2.0 * c5

    def random_kicks() -> Tuple[torch.Tensor, torch.Tensor]:
        xi = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
        eta = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
        rnd_pos = c5 * eta
        rnd_vel = c3 * xi - c4 * eta
        if fixcm and system.n_atoms > 1:
            factor = (system.n_atoms / (system.n_atoms - 1.0)) ** 0.5
            rnd_pos = rnd_pos - rnd_pos.sum(dim=0) / system.n_atoms
            rnd_vel = rnd_vel - (rnd_vel * masses).sum(dim=0) / (masses * system.n_atoms)
            rnd_pos = rnd_pos * factor
            rnd_vel = rnd_vel * factor
        return rnd_pos, rnd_vel

    energy, forces, _ = system.energy_forces()
    for step in range(n_steps):
        if callback is not None:
            e_kin = system.kinetic_energy()
            callback(step, energy, e_kin, system.temperature())

        rnd_pos, rnd_vel = random_kicks()

        accel = system.accelerations(forces)
        system.velocities = (
            system.velocities + c1 * accel - c2 * system.velocities + rnd_vel
        )

        x = system.positions.clone()
        system.positions = x + dt_fs * system.velocities + rnd_pos
        system.velocities = (system.positions - x - rnd_pos) / dt_fs

        system.maybe_rebuild_neighbors()
        energy, forces, _ = system.energy_forces()
        accel = system.accelerations(forces)

        system.velocities = (
            system.velocities + c1 * accel - c2 * system.velocities + rnd_vel
        )


# ---------------------------------------------------------------------------
# Isotropic Berendsen barostat (Berendsen et al., J. Chem. Phys. 81, 3684
# (1984)) layered on top of the same Langevin thermostat step as `langevin`
# above, restricted to cubic (orthorhombic-diagonal) cells -- the common
# "weak coupling" NPT recipe (e.g. GROMACS' `berendsen` barostat): at each
# step, after the usual Langevin position/velocity update, the box edge
# length and all positions are rescaled by a single isotropic factor `mu`
# computed from the instantaneous deviation of the virial-theorem pressure
# from the target.
#
# This is deliberately the *weak-coupling* barostat, not an extended-
# Lagrangian one (Parrinello-Rahman/Martyna-Tobias-Klein): it does not add a
# barostat degree of freedom with its own equation of motion, so it does not
# sample the exact NPT ensemble (no conserved quantity, and fluctuations are
# damped rather than physical) -- but it drives the box to the correct
# average density with a single extra parameter (`compressibility_bar`) and
# is unconditionally stable, which is the usual tradeoff made for
# equilibration/production MD where exact NPT fluctuation statistics aren't
# needed. Swap in an MTK-style barostat if that matters for a given study.
# ---------------------------------------------------------------------------
def npt_berendsen(
    system: System,
    dt_fs: float,
    n_steps: int,
    temperature_K: float,
    friction: float,
    pressure_bar: float,
    compressibility_bar: float = 4.57e-5,
    taup_fs: float = 1000.0,
    fixcm: bool = True,
    seed: Optional[int] = None,
    callback: Optional[Callable[[int, float, float, float, float, float], None]] = None,
) -> None:
    """Langevin (NVT) thermostat + isotropic Berendsen barostat (NPT), cubic
    cells only.

    `pressure_bar` is the target pressure in bar. `compressibility_bar` is
    the system's isothermal compressibility in 1/bar -- the default
    (4.57e-5/bar) is liquid water's at room temperature (the usual GROMACS
    default for aqueous systems); a solid or a very different liquid should
    pass its own value, since too large a mismatch makes the box
    over/under-correct and oscillate. `taup_fs` is the barostat relaxation
    time in fs (larger = gentler coupling, slower convergence to the target
    pressure); `friction`/`temperature_K` are the Langevin thermostat's own
    parameters, with the same meaning as in `langevin`.

    The callback, if given, is called once per step as
    ``callback(step, e_pot, e_kin, temperature, pressure_bar, volume)``.
    """
    if not all(system.pbc):
        raise ValueError("npt_berendsen requires a fully periodic system (pbc=(True, True, True)).")
    cell_np = system.cell.detach().cpu().numpy()
    if not np.allclose(cell_np, np.diag(np.diagonal(cell_np))):
        raise ValueError(
            "npt_berendsen only supports cubic/orthorhombic (diagonal) cells; "
            "got a non-diagonal cell matrix."
        )

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    masses = system.masses.unsqueeze(-1)
    temp = KB_EV * temperature_K
    sigma = torch.sqrt(2.0 * friction * temp / (masses * KE_FACTOR))

    c1 = dt_fs / 2.0 - dt_fs**2 * friction / 8.0
    c2 = dt_fs * friction / 2.0 - dt_fs**2 * friction**2 / 8.0
    c3 = np.sqrt(dt_fs) * sigma / 2.0 - dt_fs**1.5 * friction * sigma / 8.0
    c5 = dt_fs**1.5 * sigma / (2.0 * np.sqrt(3.0))
    c4 = friction / 2.0 * c5

    def random_kicks() -> Tuple[torch.Tensor, torch.Tensor]:
        xi = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
        eta = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
        rnd_pos = c5 * eta
        rnd_vel = c3 * xi - c4 * eta
        if fixcm and system.n_atoms > 1:
            factor = (system.n_atoms / (system.n_atoms - 1.0)) ** 0.5
            rnd_pos = rnd_pos - rnd_pos.sum(dim=0) / system.n_atoms
            rnd_vel = rnd_vel - (rnd_vel * masses).sum(dim=0) / (masses * system.n_atoms)
            rnd_pos = rnd_pos * factor
            rnd_vel = rnd_vel * factor
        return rnd_pos, rnd_vel

    pressure_target = pressure_bar * BAR_TO_EV_A3
    compressibility = compressibility_bar / BAR_TO_EV_A3  # now 1/(eV/Angstrom^3)

    energy, forces, stress = system.energy_forces(compute_stress=True)
    for step in range(n_steps):
        pressure_now = system.pressure(stress)
        if callback is not None:
            e_kin = system.kinetic_energy()
            callback(
                step, energy, e_kin, system.temperature(),
                pressure_now / BAR_TO_EV_A3, system.volume(),
            )

        rnd_pos, rnd_vel = random_kicks()

        accel = system.accelerations(forces)
        system.velocities = (
            system.velocities + c1 * accel - c2 * system.velocities + rnd_vel
        )

        x = system.positions.clone()
        system.positions = x + dt_fs * system.velocities + rnd_pos
        system.velocities = (system.positions - x - rnd_pos) / dt_fs

        # Berendsen barostat: isotropic cell/position rescaling toward the
        # target pressure. Velocities are left unscaled (as in ASE's
        # NPTBerendsen), since this is a weak, O(dt/tau_p) perturbation.
        mu = (
            1.0 - (dt_fs / taup_fs) * compressibility * (pressure_target - pressure_now)
        ) ** (1.0 / 3.0)
        system.cell = system.cell * mu
        system.positions = system.positions * mu

        system.maybe_rebuild_neighbors()
        energy, forces, stress = system.energy_forces(compute_stress=True)
        accel = system.accelerations(forces)

        system.velocities = (
            system.velocities + c1 * accel - c2 * system.velocities + rnd_vel
        )


# ---------------------------------------------------------------------------
# NAMD-style "Langevin piston" NPT (Feller, Zhang, Pastor & Brooks, J. Chem.
# Phys. 103, 4613 (1995)): an extended-system (MTK/Andersen-style) barostat
# whose box degree of freedom is itself propagated with Langevin dynamics
# (friction + random force), rather than npt_berendsen's deterministic weak
# coupling. Combined here with a Langevin thermostat on the atoms -- the
# same pairing NAMD itself uses for production NPT.
#
# The box's isotropic scale factor eps = ln(V/V0)/3 (equivalently, the cubic
# edge length L = L0*exp(eps)) is an extra dynamical variable with momentum
# p_eps and mass (inertia) `piston_mass`. Equations of motion (isotropic MTK
# form, e.g. Tuckerman & Martyna, J. Phys. Chem. B 104, 159 (2000); this is
# the simplified version without the particle drag's O(1/N) correction term
# some derivations include, which vanishes for large N and is dropped here
# for simplicity):
#
#     dr_i/dt   = p_i/m_i + (p_eps/W) r_i
#     dp_i/dt   = F_i - (p_eps/W) p_i
#     d(eps)/dt = p_eps/W
#     d(p_eps)/dt = 3V(P_inst - P_target) - gamma_p p_eps + R(t)
#
# with <R(t)R(t')> = 2 gamma_p W kB T delta(t-t'). Integrated below with a
# BBK (Bruenger-Brooks-Karplus) leapfrog: a half-kick of the piston momentum,
# a half-kick of the particle velocities (force + Langevin friction/noise,
# plus the exp(-mu) drag from the piston), an exact exponential box/position
# rescale-and-drift, then the same two half-kicks again with the
# recomputed forces/pressure -- the same split-operator structure used by
# real MTK/NAMD integrators, just with a simpler (BBK rather than a more
# elaborate symplectic) discretization for each piece.
# ---------------------------------------------------------------------------
def estimate_piston_mass(system: "System", temperature_K: float, period_fs: float) -> float:
    """A rough Andersen/Parrinello-Rahman-style heuristic for the isotropic
    barostat piston mass `W` [eV*fs^2], chosen so that small-amplitude
    volume oscillations have a period near `period_fs`:
    W ~ Nf*kB*T*period^2/(4*pi^2), Nf = 3*n_atoms.

    This does NOT account for the system's actual compressibility (bulk
    modulus), which the true oscillation period also depends on -- treat it
    as a starting point for `piston_mass` in `npt_langevin_piston`, not a
    guarantee; if the piston rings or drifts, tune `piston_mass`/
    `piston_friction` directly instead of only `piston_period_fs`.
    """
    ndof = 3 * system.n_atoms
    return ndof * KB_EV * temperature_K * period_fs**2 / (4.0 * np.pi**2)


def npt_langevin_piston(
    system: System,
    dt_fs: float,
    n_steps: int,
    temperature_K: float,
    friction: float,
    pressure_bar: float,
    piston_mass: Optional[float] = None,
    piston_period_fs: float = 200.0,
    piston_friction: float = 0.01,
    fixcm: bool = True,
    seed: Optional[int] = None,
    callback: Optional[Callable[[int, float, float, float, float, float], None]] = None,
) -> None:
    """NAMD-style Langevin piston NPT (see module comment above), cubic
    cells only.

    `pressure_bar` is the target pressure. `friction`/`temperature_K` are
    the atom Langevin thermostat's parameters (1/fs, K -- same convention as
    `langevin`, but integrated here with a simpler BBK scheme so it composes
    with the piston's own half-kicks). `piston_mass` [eV*fs^2] is the
    barostat's inertia; leave it None to derive one from `piston_period_fs`
    via `estimate_piston_mass` (a rough heuristic -- see its docstring).
    `piston_friction` [1/fs] damps the piston momentum, playing the same
    role `friction` plays for the atoms (NAMD's "LangevinPistonDecay" is
    this quantity's inverse).

    Unlike `npt_berendsen`, this samples genuine pressure/volume
    fluctuations around the target rather than deterministically relaxing
    toward it, at the cost of two more parameters (`piston_mass`/
    `piston_friction`) that need to be reasonably matched to the system to
    avoid a piston that rings or drifts.

    The callback, if given, is called once per step as
    ``callback(step, e_pot, e_kin, temperature, pressure_bar, volume)``.
    """
    if not all(system.pbc):
        raise ValueError(
            "npt_langevin_piston requires a fully periodic system (pbc=(True, True, True))."
        )
    cell_np = system.cell.detach().cpu().numpy()
    if not np.allclose(cell_np, np.diag(np.diagonal(cell_np))):
        raise ValueError(
            "npt_langevin_piston only supports cubic/orthorhombic (diagonal) cells; "
            "got a non-diagonal cell matrix."
        )

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    piston_mass_w = (
        piston_mass
        if piston_mass is not None
        else estimate_piston_mass(system, temperature_K, piston_period_fs)
    )

    masses = system.masses.unsqueeze(-1)
    temp = KB_EV * temperature_K
    pressure_target = pressure_bar * BAR_TO_EV_A3
    p_eps = 0.0  # piston momentum, eV*fs (conjugate to the dimensionless eps)

    base_unit_shifts = system._unit_shifts.clone()
    base_disp_unit_shifts = (
        system._disp_unit_shifts.clone() if system._disp_unit_shifts is not None else None
    )

    def resync_base_shifts() -> None:
        nonlocal base_unit_shifts, base_disp_unit_shifts
        base_unit_shifts = system._unit_shifts.clone()
        base_disp_unit_shifts = (
            system._disp_unit_shifts.clone() if system._disp_unit_shifts is not None else None
        )

    def refresh_shifts() -> None:
        # The connectivity (edge_index/unit_shifts) only changes on an
        # explicit rebuild (see resync_base_shifts, called after one); the
        # *cartesian* shifts derived from it must still track the box on
        # every step the box itself changes, exactly as in the strain
        # finite-difference tests -- otherwise positions and shifts
        # describe inconsistent geometries.
        new_cell = system.cell
        system._shifts = base_unit_shifts @ new_cell
        if base_disp_unit_shifts is not None:
            system._disp_shifts = base_disp_unit_shifts @ new_cell

    def particle_half_kick(forces: torch.Tensor, mu: float) -> None:
        accel = system.accelerations(forces)
        noise = torch.randn((system.n_atoms, 3), generator=gen).to(system.device)
        noise_std = torch.sqrt(2.0 * friction * temp / masses / KE_FACTOR * (dt_fs / 2.0))
        v = system.velocities * float(np.exp(-mu))  # drag from the piston coupling
        v = v + (dt_fs / 2.0) * (accel - friction * v) + noise_std * noise
        if fixcm and system.n_atoms > 1:
            com_v = (masses * v).sum(dim=0) / masses.sum()
            v = v - com_v
        system.velocities = v

    def piston_half_kick(pressure_now: float) -> None:
        nonlocal p_eps
        volume = system.volume()
        f_piston = 3.0 * volume * (pressure_now - pressure_target)
        noise = float(torch.randn((1,), generator=gen).item())
        noise_std = float(np.sqrt(2.0 * piston_friction * piston_mass_w * temp * (dt_fs / 2.0)))
        p_eps = (
            p_eps
            + (dt_fs / 2.0) * (f_piston - piston_friction * p_eps)
            + noise_std * noise
        )

    energy, forces, stress = system.energy_forces(compute_stress=True)
    for step in range(n_steps):
        pressure_now = system.pressure(stress)
        if callback is not None:
            e_kin = system.kinetic_energy()
            callback(
                step, energy, e_kin, system.temperature(),
                pressure_now / BAR_TO_EV_A3, system.volume(),
            )

        piston_half_kick(pressure_now)
        particle_half_kick(forces, mu=(p_eps / piston_mass_w) * (dt_fs / 2.0))

        mu_full = (p_eps / piston_mass_w) * dt_fs
        scale = float(np.exp(mu_full))
        system.cell = system.cell * scale
        system.positions = system.positions * scale + dt_fs * system.velocities
        refresh_shifts()

        if system.maybe_rebuild_neighbors():
            resync_base_shifts()
        energy, forces, stress = system.energy_forces(compute_stress=True)
        pressure_now = system.pressure(stress)

        particle_half_kick(forces, mu=(p_eps / piston_mass_w) * (dt_fs / 2.0))
        piston_half_kick(pressure_now)


# ---------------------------------------------------------------------------
# Model loading helpers, shared with scripts/gpu_md_benchmark.py.
# ---------------------------------------------------------------------------
def load_pbe0_model(path: str, device: str) -> torch.nn.Module:
    from mace.tools import load_full_model

    model = load_full_model(path, device=device)
    model.eval()
    return model


def load_combined_model(
    pbe0_path: str,
    xdm_path: str,
    device: str,
    dispersion_cutoff: float = 14.0,
    a1: float = 0.4186,
    a2: float = 2.6791,
    dispersion_cache_skin: float = 2.0,
    damping: str = "bj",
) -> torch.nn.Module:
    """Build a MACEXDMDispersion combined potential (macepbe0 + macexdm) from
    a short-range MACE-PBE0 model and a trained AtomicXDMMACE model, matching
    `MACEXDMDispersionCalculator`'s own construction (see
    `mace/calculators/xdm_dispersion.py`).

    The dispersion term's Verlet-skin pair cache (XDMDispersionEnergy's
    use_position_cache) is turned on here: this is exactly the safe case for
    it (a single structure evaluated repeatedly across an MD/relaxation loop
    with small per-step displacements) -- measured on an H100, the dispersion
    pair search was 80-90% of the total per-step cost above dense_max_nodes
    atoms without it. See mace/modules/xdm_dispersion.py's module docstring."""
    from mace.calculators.mace import get_model_dtype
    from mace.data import mlxdm_2x_polarizability_reference
    from mace.modules import MACEXDMDispersion, XDMDispersionEnergy, load_xdm_model
    from mace.tools import AtomicNumberTable, load_full_model

    short_range_model = load_full_model(pbe0_path, device=device)
    xdm_model = load_xdm_model(xdm_path, device=device)

    default_dtype = get_model_dtype(short_range_model)
    if get_model_dtype(xdm_model) != default_dtype:
        xdm_model = xdm_model.double() if default_dtype == "float64" else xdm_model.float()

    xdm_z_table = AtomicNumberTable(xdm_model.atomic_numbers.tolist())
    ref = mlxdm_2x_polarizability_reference(xdm_z_table)
    dispersion_energy = XDMDispersionEnergy(
        alpha_free=ref["alpha_free"],
        v_free=ref["v_free"],
        cutoff=dispersion_cutoff,
        a1=a1,
        a2=a2,
        use_position_cache=True,
        cache_skin=dispersion_cache_skin,
        damping=damping,
        atomic_numbers=xdm_z_table.zs,
    )

    model = MACEXDMDispersion(
        short_range_model=short_range_model,
        xdm_model=xdm_model,
        dispersion_energy=dispersion_energy,
    ).to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a MACE-PBE0 model file")
    parser.add_argument(
        "--xdm-model",
        default=None,
        help="Optional path to a trained AtomicXDMMACE model/checkpoint; if given, "
        "runs the demo against the combined macepbe0+macexdm potential instead of "
        "the bare --model.",
    )
    parser.add_argument(
        "--damping", choices=("bj", "z"), default="bj",
        help="Dispersion damping with --xdm-model: Becke-Johnson (default) or XDM(Z)",
    )
    parser.add_argument("--xyz", default=None, help="Optional (extended) XYZ file to load")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fmax", type=float, default=0.03, help="Force convergence, eV/Angstrom")
    parser.add_argument("--min-steps", type=int, default=200)
    parser.add_argument("--md-steps", type=int, default=200)
    parser.add_argument("--dt", type=float, default=1.0, help="MD timestep, fs")
    parser.add_argument("--temperature", type=float, default=300.0, help="Initial temperature, K")
    parser.add_argument("--friction", type=float, default=0.01, help="Langevin friction, 1/fs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    if args.xdm_model is not None:
        if args.xyz is None:
            raise SystemExit(
                "--xdm-model requires --xyz: the combined macepbe0+macexdm potential "
                "only supports finite (non-periodic) molecules, not the default "
                "periodic Cu demo structure."
            )
        model = load_combined_model(
            args.model, args.xdm_model, device=args.device, damping=args.damping
        )
    else:
        model = load_pbe0_model(args.model, device=args.device)

    if args.xyz is not None:
        atomic_numbers, positions, cell = read_xyz(args.xyz)
        pbc = (True, True, True) if cell is not None else (False, False, False)
    else:
        atomic_numbers, positions, cell = demo_structure()
        pbc = (True, True, True)

    system = System(
        model=model,
        atomic_numbers=atomic_numbers,
        positions=positions,
        cell=cell,
        pbc=pbc,
        device=args.device,
    )

    print(f"System: {system.n_atoms} atoms on {system.device}, r_max={system.r_max:.2f} A")

    print("\n--- FIRE minimization ---")

    def min_cb(step: int, energy: float, fmax_now: float) -> None:
        if step % 10 == 0:
            print(f"step {step:4d}  E = {energy:12.4f} eV  fmax = {fmax_now:8.4f} eV/A")

    e_final = minimize_fire(system, fmax=args.fmax, steps=args.min_steps, callback=min_cb)
    print(f"Converged energy: {e_final:.4f} eV")

    print("\n--- Velocity-Verlet MD (NVE) ---")
    init_maxwell_boltzmann(system, temperature_K=args.temperature, seed=args.seed)

    def md_cb(step: int, energy: float, e_kin: float, temperature: float) -> None:
        if step % 10 == 0:
            print(
                f"step {step:4d}  E_pot = {energy:12.4f} eV  E_kin = {e_kin:8.4f} eV  "
                f"E_tot = {energy + e_kin:12.4f} eV  T = {temperature:7.1f} K"
            )

    velocity_verlet(system, dt_fs=args.dt, n_steps=args.md_steps, callback=md_cb)

    print("\n--- Langevin MD (NVT) ---")
    langevin(
        system,
        dt_fs=args.dt,
        n_steps=args.md_steps,
        temperature_K=args.temperature,
        friction=args.friction,
        seed=args.seed,
        callback=md_cb,
    )


if __name__ == "__main__":
    main()
