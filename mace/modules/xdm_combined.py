###########################################################################################
# Combines a short-range MACE energy/forces model with a trained AtomicXDMMACE
# dispersion-coefficient model into a single potential:
#
#     E_total = E_short_range(structure) + E_XDM_dispersion(structure)
#
# This mirrors RowleyGroup/MLXDM's own ANIDispersion module, which is a plain
# sum of an ANI backbone's energy and a dispersion model's energy (verified
# from its source: `energy = species_energy[1] + self.disp_model(x)[1]`) --
# the standard DFT+D-style recipe, where the short-range model is trained on
# dispersion-deficient reference energies (e.g. bare PBE0) and XDM supplies
# the missing long-range correlation on top, rather than any joint/residual
# training scheme.
###########################################################################################

import logging
from typing import Dict, Optional

import torch

from .utils import compute_forces, compute_forces_virials, get_symmetric_displacement
from .xdm_dispersion import XDMDispersionEnergy

HARTREE_TO_EV = 27.211386245988


class MACEXDMDispersion(torch.nn.Module):
    """Additive combination of a short-range MACE energy model and an XDM
    dispersion correction built from a trained AtomicXDMMACE.

    The two sub-models are independently trained and may each use their own
    AtomicNumberTable/element ordering. The caller only needs to build one
    AtomicData graph, keyed to ``xdm_model``'s z_table (e.g. via
    ``build_xdm_atomic_data``/``XDMHDF5Dataset``); this class re-derives the
    short-range model's own one-hot ``node_attrs`` from the atomic numbers
    recovered out of that graph, so the two z_tables never need to match.

    Assumes both sub-models are single-head (or that head index 0 is the
    correct one for the short-range model); a multi-head foundation-model
    backbone would need an explicit ``head`` field threaded through, which is
    not yet supported here.
    """

    z_to_index_sr: torch.Tensor
    xdm_atomic_numbers_table: torch.Tensor
    hartree_to_ev: torch.Tensor

    def __init__(
        self,
        short_range_model: torch.nn.Module,
        xdm_model: torch.nn.Module,
        dispersion_energy: XDMDispersionEnergy,
        hartree_to_ev: float = HARTREE_TO_EV,
    ):
        super().__init__()
        self.short_range_model = short_range_model
        self.xdm_model = xdm_model
        self.dispersion_energy = dispersion_energy
        self.register_buffer(
            "hartree_to_ev", torch.tensor(hartree_to_ev, dtype=torch.get_default_dtype())
        )

        xdm_zs = xdm_model.atomic_numbers.tolist()
        sr_zs = short_range_model.atomic_numbers.tolist()
        max_z = max(max(xdm_zs), max(sr_zs))
        z_to_index_sr = torch.full((max_z + 1,), -1, dtype=torch.long)
        for idx, z in enumerate(sr_zs):
            z_to_index_sr[z] = idx
        self.register_buffer("z_to_index_sr", z_to_index_sr)
        self.register_buffer(
            "xdm_atomic_numbers_table", torch.tensor(xdm_zs, dtype=torch.long)
        )
        self.num_elements_sr = len(sr_zs)

        # forward() reuses the ONE AtomicData graph it's given for both
        # sub-models -- it never rebuilds a second graph at the short-range
        # model's own r_max. If that graph was cut off at xdm_model.r_max (the
        # common convention, since callers build it keyed to the XDM z_table)
        # and short_range_model needs a wider cutoff, real neighbors within its
        # r_max are simply missing from edge_index, silently shrinking its
        # receptive field. This can't see what cutoff the caller actually used
        # to build the graph, only the two models' own r_max, so it's a
        # best-effort warning, not a guarantee -- the fix belongs at the graph
        # construction call (use cutoff=max(short_range_model.r_max,
        # xdm_model.r_max); see MACEXDMDispersionCalculator.r_max).
        try:
            sr_r_max = float(short_range_model.r_max.item())
            xdm_r_max = float(xdm_model.r_max.item())
        except AttributeError:
            sr_r_max = xdm_r_max = None
        if sr_r_max is not None and sr_r_max > xdm_r_max:
            logging.warning(
                f"short_range_model.r_max ({sr_r_max}) > xdm_model.r_max "
                f"({xdm_r_max}). If the AtomicData graph passed to forward() "
                f"was built at xdm_model's r_max (the usual convention), the "
                f"short-range model will silently lose real neighbors beyond "
                f"{xdm_r_max} A. Build the graph with "
                f"cutoff=max(short_range_model.r_max, xdm_model.r_max) instead."
            )

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        training: bool = False,
        compute_force: bool = True,
        compute_virials: bool = False,
        compute_stress: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        # Periodic structures carry a second, larger-cutoff neighbor list for
        # the dispersion sum (``disp_edge_index``/``disp_shifts``/
        # ``disp_unit_shifts``, from ``build_xdm_atomic_data``), since the
        # dispersion range (e.g. 14 A) is usually well beyond the short-range
        # model's own message-passing cutoff; a finite (non-periodic)
        # molecule has none of these, and falls back to
        # ``XDMDispersionEnergy``'s own dense/cell-list pair search.
        #
        # ``compute_virials``/``compute_stress`` apply the standard MACE
        # symmetric-strain trick (see ``get_symmetric_displacement``) to get
        # a correct *total* virial/stress -- one that includes the strain
        # dependence of all three energy contributions: the short-range
        # model, the per-atom XDM moments (M1/M2/M3/Veff depend on the local
        # atomic environment, which strain changes), and the dispersion
        # pair sum itself. All three are threaded through the *same* shared
        # ``displacement`` leaf tensor, so a single
        # ``torch.autograd.grad(total_energy, [positions, displacement])``
        # call at the end correctly sums every contribution's share of the
        # virial -- exactly as it would if this were one energy model
        # instead of three terms combined by hand.
        num_graphs = int(data["ptr"].numel() - 1)
        data["positions"].requires_grad_(True)
        orig_positions = data["positions"]

        need_displacement = compute_virials or compute_stress
        displacement: Optional[torch.Tensor] = None
        if need_displacement:
            displacement = torch.zeros(
                (num_graphs, 3, 3),
                dtype=orig_positions.dtype,
                device=orig_positions.device,
            )
            displacement.requires_grad_(True)

        xdm_out = self.xdm_model(
            data, compute_displacement=need_displacement, displacement=displacement
        )
        displacement = xdm_out["displacement"]
        positions = data["positions"]  # strain-displaced in place above, if requested

        xdm_element_idx = torch.argmax(data["node_attrs"], dim=-1)
        atomic_numbers_per_atom = self.xdm_atomic_numbers_table[xdm_element_idx]
        sr_element_idx = self.z_to_index_sr[atomic_numbers_per_atom]
        if bool((sr_element_idx < 0).any()):
            missing = torch.unique(atomic_numbers_per_atom[sr_element_idx < 0]).tolist()
            raise ValueError(
                f"Short-range model does not support atomic numbers {missing} "
                f"present in this structure."
            )
        node_attrs_sr = torch.nn.functional.one_hot(
            sr_element_idx, num_classes=self.num_elements_sr
        ).to(dtype=data["node_attrs"].dtype)

        # sr_data is a shallow dict copy taken *after* xdm_model's
        # displacement step, so it already carries the (possibly
        # strain-displaced) positions/shifts for the shared main graph.
        sr_data = dict(data)
        sr_data["node_attrs"] = node_attrs_sr
        short_range_out = self.short_range_model(
            sr_data, training=training, compute_force=False
        )

        disp_edge_index = data.get("disp_edge_index")
        if disp_edge_index is not None:
            if displacement is not None:
                disp_positions, disp_shifts, displacement = get_symmetric_displacement(
                    positions=orig_positions,
                    unit_shifts=data["disp_unit_shifts"],
                    cell=data["cell"],
                    edge_index=disp_edge_index,
                    num_graphs=num_graphs,
                    batch=data["batch"],
                    displacement=displacement,
                )
            else:
                disp_positions = positions
                disp_shifts = data["disp_shifts"]
            e_disp_hartree = self.dispersion_energy(
                positions=disp_positions,
                node_attrs=data["node_attrs"],
                batch=data["batch"],
                num_graphs=num_graphs,
                xdm_atomic=xdm_out["xdm_atomic"],
                edge_index=disp_edge_index,
                shifts=disp_shifts,
            )
        else:
            e_disp_hartree = self.dispersion_energy(
                positions=positions,
                node_attrs=data["node_attrs"],
                batch=data["batch"],
                num_graphs=num_graphs,
                xdm_atomic=xdm_out["xdm_atomic"],
            )
        e_disp_ev = e_disp_hartree * self.hartree_to_ev
        total_energy = short_range_out["energy"] + e_disp_ev

        forces: Optional[torch.Tensor] = None
        virials: Optional[torch.Tensor] = None
        stress: Optional[torch.Tensor] = None
        if need_displacement:
            forces, virials, stress = compute_forces_virials(
                energy=total_energy,
                positions=positions,
                displacement=displacement,
                cell=data["cell"],
                training=training,
                compute_stress=compute_stress,
            )
        elif compute_force:
            forces = compute_forces(total_energy, positions, training=training)

        return {
            "energy": total_energy,
            "forces": forces,
            "virials": virials,
            "stress": stress,
            "short_range_energy": short_range_out["energy"],
            "dispersion_energy": e_disp_ev,
            "xdm_atomic": xdm_out["xdm_atomic"],
        }
