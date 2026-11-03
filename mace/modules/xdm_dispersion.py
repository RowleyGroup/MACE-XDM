###########################################################################################
# Differentiable Becke-Johnson-damped XDM dispersion energy, computed from
# per-atom M1, M2, M3 (exchange-hole moments) and Veff (effective volume) --
# the quantities AtomicXDMMACE predicts.
#
# Formulas and reference constants transcribed from RowleyGroup/MLXDM
# (torchanipbe0/dispersion/nn.py: C6/C8/C10CombineLayer, PolarizabilityLayer,
# vanderWaalsLayer, EnergyLayer). Operates on whole (finite, non-periodic)
# molecules, matched into pairs by graph membership and cutoff.
#
# For small structures (the typical training case: batches of independent
# molecules of up to a few hundred atoms each) pairs are found via a dense
# [n_nodes, n_nodes] distance matrix -- cheap relative to either neural
# network's forward pass, and simplest to keep exactly-differentiable.
#
# Above _DENSE_MAX_NODES, that dense matrix (and the same-sized boolean masks
# built alongside it) becomes the dominant memory cost -- O(n_nodes^2) -- which
# matters once this module is driven by an MD loop over a single large (e.g.
# multi-hundred to multi-thousand atom) structure rather than a batch of small
# ones. Above the threshold, pairs are instead found with a cell-list neighbor
# search (matscipy, the same backend `mace.data.neighborhood.get_neighborhood`
# uses for the short-range MACE cutoff), run once per graph on CPU -- giving
# memory that scales with the true number of within-cutoff pairs instead of
# with n_nodes^2. The per-pair energy formulas afterwards are identical in
# both cases; only how (idx_i, idx_j, r) are produced differs.
###########################################################################################

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from mace.data.neighborhood import get_neighborhood
from mace.tools.scatter import scatter_sum

BOHR_TO_ANGSTROM = 0.529177249


@torch.jit.unused
def _validate_shapes(alpha_free: torch.Tensor, v_free: torch.Tensor) -> None:
    assert alpha_free.shape == v_free.shape
    assert alpha_free.dim() == 1


def _mirror_pair_mask(idx_i: torch.Tensor, idx_j: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Selects exactly one direction of each undirected pair out of a
    symmetric directed neighbor list (every (i, j, S) edge's mirror
    (j, i, -S) is also present, since matscipy's neighbour_list -- unlike
    the dense/triu path below -- returns both directions).

    For i != j, keeping i < j keeps exactly one of the two, since both
    directions have the same |i - j| gap. For i == j (an atom interacting
    with its own periodic image, possible once the cutoff is comparable to
    the cell size), i < j can't disambiguate, so the tie is broken on the
    shift vector itself: keep the one whose first nonzero Cartesian
    component is positive, which likewise keeps exactly one of (S, -S).
    """
    eps = 1e-8
    different = idx_i < idx_j
    sx, sy, sz = shifts[:, 0], shifts[:, 1], shifts[:, 2]
    zero_x, zero_y = sx.abs() <= eps, sy.abs() <= eps
    shift_positive = (sx > eps) | (zero_x & (sy > eps)) | (zero_x & zero_y & (sz > eps))
    same = (idx_i == idx_j) & shift_positive
    return different | same


class XDMDispersionEnergy(torch.nn.Module):
    """Becke-Johnson-damped XDM dispersion energy.

    Given per-atom (M1, M2, M3, Veff) -- e.g. from AtomicXDMMACE -- and
    positions, computes the total (summed C6+C8+C10) dispersion energy per
    structure in a batch. Output is in Hartree (the natural unit of the XDM
    combining-rule formulas, since M1/M2/M3/Veff/alpha_free/v_free are all in
    atomic units); convert to eV (x 27.211386245988) before adding to a MACE
    energy model's output, which is conventionally in eV.

    Pairs are found one of two ways:

    - For finite (non-periodic) molecules, when ``edge_index``/``shifts``
      are not given: the dense/cell-list search below (see module
      docstring), restricted to same-graph atoms via ``batch``.
    - For periodic structures (MD under PBC): pass a precomputed
      ``edge_index``/``shifts`` pair from a periodic neighbor search at this
      module's ``cutoff`` (e.g. ``mace.data.neighborhood.get_neighborhood``
      with ``pbc``/``cell`` set) -- see ``build_xdm_atomic_data``. That
      neighbor list is symmetric (directed both ways, with minimum-image
      shifts), so ``_mirror_pair_mask`` keeps exactly one direction of each
      physical pair before summing.
    """

    alpha_free: torch.Tensor
    v_free: torch.Tensor

    # Above this many nodes, switch pair-finding from a dense [n,n] distance
    # matrix to a cell-list neighbor search (see module docstring).
    _DENSE_MAX_NODES = 512

    def __init__(
        self,
        alpha_free: Union[np.ndarray, torch.Tensor],
        v_free: Union[np.ndarray, torch.Tensor],
        cutoff: float = 14.0,
        a1: float = 0.4186,
        a2: float = 2.6791,
    ):
        super().__init__()
        alpha_free_t = torch.as_tensor(alpha_free, dtype=torch.get_default_dtype())
        v_free_t = torch.as_tensor(v_free, dtype=torch.get_default_dtype())
        _validate_shapes(alpha_free_t, v_free_t)
        self.register_buffer("alpha_free", alpha_free_t)  # [n_elements]
        self.register_buffer("v_free", v_free_t)  # [n_elements]
        self.register_buffer("cutoff", torch.tensor(cutoff, dtype=torch.get_default_dtype()))
        self.register_buffer("a1", torch.tensor(a1, dtype=torch.get_default_dtype()))
        self.register_buffer("a2", torch.tensor(a2, dtype=torch.get_default_dtype()))
        self.register_buffer(
            "bohr_to_angstrom", torch.tensor(BOHR_TO_ANGSTROM, dtype=torch.get_default_dtype())
        )

    def _dense_pairs(
        self, positions: torch.Tensor, batch: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pair-finding via a dense [n,n] distance matrix. O(n_nodes^2) memory
        -- only used below _DENSE_MAX_NODES nodes (see module docstring)."""
        n_nodes = positions.shape[0]
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)  # [n,n,3]
        dist = torch.linalg.norm(diff, dim=-1)  # [n,n]

        same_graph = batch.unsqueeze(1) == batch.unsqueeze(0)
        upper = torch.triu(
            torch.ones(n_nodes, n_nodes, dtype=torch.bool, device=positions.device),
            diagonal=1,
        )
        within_cutoff = dist < self.cutoff
        mask = same_graph & upper & within_cutoff

        idx_i, idx_j = torch.nonzero(mask, as_tuple=True)
        r = dist[idx_i, idx_j]
        return idx_i, idx_j, r

    def _sparse_pairs(
        self, positions: torch.Tensor, batch: torch.Tensor, num_graphs: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pair-finding via a per-graph cell-list neighbor search (CPU,
        matscipy). Memory scales with the number of within-cutoff pairs
        rather than n_nodes^2 -- used above _DENSE_MAX_NODES nodes."""
        cutoff = float(self.cutoff.item())
        positions_np = positions.detach().cpu().numpy()
        batch_np = batch.detach().cpu().numpy()

        all_i: List[torch.Tensor] = []
        all_j: List[torch.Tensor] = []
        for g in range(num_graphs):
            node_idx_np = np.nonzero(batch_np == g)[0]
            if node_idx_np.size < 2:
                continue
            edge_index, _, _, _ = get_neighborhood(
                positions=positions_np[node_idx_np], cutoff=cutoff
            )
            sender, receiver = edge_index[0], edge_index[1]
            keep = sender < receiver  # one direction per pair, like triu(diagonal=1)
            if not keep.any():
                continue
            node_idx = torch.as_tensor(node_idx_np, dtype=torch.long)
            sender = torch.as_tensor(sender[keep], dtype=torch.long)
            receiver = torch.as_tensor(receiver[keep], dtype=torch.long)
            all_i.append(node_idx[sender])
            all_j.append(node_idx[receiver])

        if not all_i:
            empty = torch.empty(0, dtype=torch.long, device=positions.device)
            return empty, empty, positions.new_zeros(0)

        idx_i = torch.cat(all_i).to(positions.device)
        idx_j = torch.cat(all_j).to(positions.device)
        diff = positions[idx_i] - positions[idx_j]  # [n_pairs, 3]
        r = torch.linalg.norm(diff, dim=-1)  # [n_pairs]
        return idx_i, idx_j, r

    def _periodic_pairs(
        self, positions: torch.Tensor, edge_index: torch.Tensor, shifts: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pair-finding from a precomputed periodic neighbor list (minimum
        image via explicit cell shifts). ``cutoff`` here must match (or be
        tighter than) the cutoff used to build ``edge_index``, since the
        caller -- not this method -- is responsible for the neighbor search
        itself (see ``build_xdm_atomic_data``)."""
        idx_i_all, idx_j_all = edge_index[0], edge_index[1]
        keep = _mirror_pair_mask(idx_i_all, idx_j_all, shifts)
        idx_i, idx_j = idx_i_all[keep], idx_j_all[keep]
        diff = positions[idx_j] - positions[idx_i] + shifts[keep]  # [n_pairs, 3]
        r = torch.linalg.norm(diff, dim=-1)  # [n_pairs]
        within_cutoff = r < self.cutoff
        return idx_i[within_cutoff], idx_j[within_cutoff], r[within_cutoff]

    def forward(
        self,
        positions: torch.Tensor,  # [n_nodes, 3], Angstrom
        node_attrs: torch.Tensor,  # [n_nodes, n_elements], one-hot
        batch: torch.Tensor,  # [n_nodes], graph index per atom
        num_graphs: int,
        xdm_atomic: torch.Tensor,  # [n_nodes, 4] = (M1, M2, M3, Veff), atomic units
        return_components: bool = False,
        edge_index: Optional[torch.Tensor] = None,  # [2, n_edges], periodic pairs
        shifts: Optional[torch.Tensor] = None,  # [n_edges, 3], Angstrom
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        # [num_graphs] Hartree, or (if return_components) a dict with the
        # separate C6/C8/C10 terms alongside "total" -- e.g. to judge how much
        # of a dispersion-energy error traces back to each term.
        m1 = xdm_atomic[:, 0]
        m2 = xdm_atomic[:, 1]
        m3 = xdm_atomic[:, 2]
        veff = xdm_atomic[:, 3]

        alpha_free_atom = torch.matmul(node_attrs, self.alpha_free.to(dtype=node_attrs.dtype))
        v_free_atom = torch.matmul(node_attrs, self.v_free.to(dtype=node_attrs.dtype))
        alpha = veff * alpha_free_atom / v_free_atom  # [n_nodes]

        if edge_index is not None:
            idx_i, idx_j, r = self._periodic_pairs(positions, edge_index, shifts)
        else:
            n_nodes = positions.shape[0]
            if n_nodes > self._DENSE_MAX_NODES:
                idx_i, idx_j, r = self._sparse_pairs(positions, batch, num_graphs)
            else:
                idx_i, idx_j, r = self._dense_pairs(positions, batch)

        if idx_i.numel() == 0:
            zeros = torch.zeros(num_graphs, dtype=positions.dtype, device=positions.device)
            if return_components:
                return {"total": zeros, "e6": zeros, "e8": zeros, "e10": zeros}
            return zeros

        m1_i, m1_j = m1[idx_i], m1[idx_j]
        m2_i, m2_j = m2[idx_i], m2[idx_j]
        m3_i, m3_j = m3[idx_i], m3[idx_j]
        alpha_i, alpha_j = alpha[idx_i], alpha[idx_j]

        denom = m1_i / alpha_i + m1_j / alpha_j
        c6 = m1_i * m1_j / denom
        c8 = 1.5 * (m1_i * m2_j + m1_j * m2_i) / denom
        c10 = 2.0 * (m1_i * m3_j + m3_i * m1_j + 2.1 * m2_i * m2_j) / denom

        r_crit = (
            torch.sqrt(c8 / c6) + torch.pow(c10 / c6, 0.25) + torch.sqrt(c10 / c8)
        ) / 3.0  # bohr
        r_vdw = self.a2 + self.a1 * r_crit * self.bohr_to_angstrom  # Angstrom

        e6_pair = -c6 / (r.pow(6) + r_vdw.pow(6)) * self.bohr_to_angstrom.pow(6)
        e8_pair = -c8 / (r.pow(8) + r_vdw.pow(8)) * self.bohr_to_angstrom.pow(8)
        e10_pair = -c10 / (r.pow(10) + r_vdw.pow(10)) * self.bohr_to_angstrom.pow(10)

        graph_idx = batch[idx_i]
        total = scatter_sum(
            e6_pair + e8_pair + e10_pair, graph_idx, dim=0, dim_size=num_graphs
        )
        if return_components:
            return {
                "total": total,
                "e6": scatter_sum(e6_pair, graph_idx, dim=0, dim_size=num_graphs),
                "e8": scatter_sum(e8_pair, graph_idx, dim=0, dim_size=num_graphs),
                "e10": scatter_sum(e10_pair, graph_idx, dim=0, dim_size=num_graphs),
            }
        return total
