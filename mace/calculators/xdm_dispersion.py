###########################################################################################
# ASE calculator for a MACEXDMDispersion combined potential: a short-range MACE
# energy model plus an XDM dispersion correction from a trained AtomicXDMMACE.
###########################################################################################

from typing import Optional

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from mace.calculators.mace import get_model_dtype
from mace.data import build_xdm_atomic_data, mlxdm_2x_polarizability_reference
from mace.modules import MACEXDMDispersion, XDMDispersionEnergy, load_xdm_model
from mace.tools import AtomicNumberTable, load_full_model
from mace.tools import torch_tools
from mace.tools.torch_geometric.batch import Batch


class MACEXDMDispersionCalculator(Calculator):
    """ASE calculator for E_total = E_short_range(MACE) + E_dispersion(XDM).

    Loads a short-range MACE energy model (a full ``torch.save``'d module,
    e.g. ``<model_dir>/<name>.model`` from ``mace_run_train``) and a trained
    AtomicXDMMACE model -- which may be either a full saved module or a
    ``mace_run_train_xdm`` training checkpoint (``<name>_{latest,best}.pt``);
    both are handled automatically. Builds the dispersion-energy module from
    MLXDM's fixed reference constants by default (override with
    ``alpha_free``/``v_free`` for a different element set), and exposes the
    combination as a normal ASE calculator.

    Supports both finite molecules and periodic structures. For a periodic
    ``atoms`` (``atoms.pbc.any()``), a second neighbor list is built at
    ``dispersion_cutoff`` (typically well beyond the short-range/XDM models'
    own message-passing cutoff) using minimum-image shifts, and requesting
    ``"stress"`` computes the full virial/stress via the standard MACE
    symmetric-strain trick, covering all three energy contributions
    (short-range, XDM moments, dispersion pair sum) -- see
    ``mace.modules.xdm_combined.MACEXDMDispersion``. Only orthorhombic (and
    in particular cubic) cells have been validated for MD use here; a
    general triclinic cell is accepted by the underlying neighbor search but
    is not exercised by this project's own tests/GPU MD engine.

    ``damping="z"`` selects XDM(Z) damping (one parameter, ``z_damp``, default
    the PBE0/aug-cc-pVTZ value) in place of the default Becke-Johnson damping
    (``a1``/``a2``); the predicted moments and C6/C8/C10 are unchanged.

    ``switching=True`` (default) switches each pair energy smoothly to zero
    between 0.66 * ``dispersion_cutoff`` and ``dispersion_cutoff``, as in MLXDM2;
    ``switching=False`` truncates at the cutoff.
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        short_range_model_path: str,
        xdm_model_path: str,
        device: str = "cpu",
        r_max: Optional[float] = None,
        dispersion_cutoff: float = 14.0,
        a1: float = 0.4186,
        a2: float = 2.6791,
        alpha_free: Optional[np.ndarray] = None,
        v_free: Optional[np.ndarray] = None,
        dispersion_cache_skin: float = 2.0,
        damping: str = "bj",
        z_damp: Optional[float] = None,
        switching: bool = True,
        **kwargs,
    ):
        Calculator.__init__(self, **kwargs)
        self.device = torch.device(device)

        short_range_model = load_full_model(short_range_model_path, device=self.device)
        xdm_model = load_xdm_model(xdm_model_path, device=self.device)

        self.default_dtype = get_model_dtype(short_range_model)
        xdm_dtype = get_model_dtype(xdm_model)
        if xdm_dtype != self.default_dtype:
            xdm_model = (
                xdm_model.double()
                if self.default_dtype == "float64"
                else xdm_model.float()
            )

        xdm_z_table = AtomicNumberTable(xdm_model.atomic_numbers.tolist())
        if alpha_free is None or v_free is None:
            ref = mlxdm_2x_polarizability_reference(xdm_z_table)
            alpha_free = ref["alpha_free"]
            v_free = ref["v_free"]
        # use_position_cache=True: an ASE Dynamics/Optimizer calls calculate()
        # on this same Atoms object over and over with small per-step moves --
        # exactly the case the Verlet-skin pair cache is safe and built for
        # (see XDMDispersionEnergy's module docstring).
        dispersion_energy = XDMDispersionEnergy(
            alpha_free=alpha_free,
            v_free=v_free,
            cutoff=dispersion_cutoff,
            a1=a1,
            a2=a2,
            use_position_cache=True,
            cache_skin=dispersion_cache_skin,
            damping=damping,
            atomic_numbers=xdm_z_table.zs,
            switching=switching,
            **({} if z_damp is None else {"z_damp": z_damp}),
        )

        self.model = MACEXDMDispersion(
            short_range_model=short_range_model,
            xdm_model=xdm_model,
            dispersion_energy=dispersion_energy,
        ).to(self.device)
        self.model.eval()

        self.z_table = xdm_z_table
        # Both sub-models share the one AtomicData graph built below; it must be
        # cut off at least as wide as either model needs, or the short-range
        # model silently loses real within-its-cutoff neighbors whenever its
        # r_max exceeds the XDM model's.
        self.r_max = (
            r_max
            if r_max is not None
            else max(float(xdm_model.r_max.item()), float(short_range_model.r_max.item()))
        )
        self.dispersion_cutoff = dispersion_cutoff
        self._last_atoms_id: Optional[int] = None

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        Calculator.calculate(self, atoms)
        if properties is None:
            properties = ["energy"]
        compute_stress = "stress" in properties

        is_periodic = bool(atoms.pbc.any())
        pbc = tuple(bool(p) for p in atoms.pbc) if is_periodic else None
        cell = np.array(atoms.get_cell()) if is_periodic else None
        if compute_stress and not is_periodic:
            raise ValueError(
                "stress is undefined for a non-periodic (pbc all False) structure."
            )

        # The dispersion position cache (use_position_cache=True above) can only
        # tell structures apart by shape/displacement, not identity -- reusing
        # this calculator across distinct Atoms objects (e.g. a screening loop
        # over many molecules) would otherwise silently reuse a previous
        # molecule's stale pair list. An ASE Dynamics/Optimizer loop keeps
        # calling calculate() on the SAME Atoms object, so id(atoms) alone
        # distinguishes "still the same trajectory" from "a different molecule".
        if id(atoms) != self._last_atoms_id:
            self.model.dispersion_energy.reset_cache()
            self._last_atoms_id = id(atoms)

        targets = np.zeros((len(atoms), 4))
        with torch_tools.default_dtype(self.default_dtype):
            graph = build_xdm_atomic_data(
                atomic_numbers=atoms.get_atomic_numbers(),
                positions=atoms.get_positions(),
                xdm_targets=targets,
                z_table=self.z_table,
                cutoff=self.r_max,
                pbc=pbc,
                cell=cell,
                dispersion_cutoff=self.dispersion_cutoff if is_periodic else None,
            )
            batch = Batch.from_data_list([graph]).to(self.device)
            data = batch.to_dict()

            out = self.model(
                data, training=False, compute_force=True, compute_stress=compute_stress
            )

        energy = float(out["energy"].detach().cpu().numpy()[0])
        forces = out["forces"].detach().cpu().numpy()

        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": forces,
        }
        if compute_stress:
            stress = out["stress"].detach().cpu().numpy()[0]
            self.results["stress"] = full_3x3_to_voigt_6_stress(stress)
