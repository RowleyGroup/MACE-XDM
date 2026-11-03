"""Tests for the ASE-free GPU minimization / velocity-Verlet / Langevin /
NPT-Berendsen / NPT-Langevin-piston MD helpers in scripts/gpu_md.py. Uses
small randomly-initialized MACE/AtomicXDMMACE models (no foundation-model
checkpoint needed) so the suite stays fast."""

import numpy as np
import pytest
import torch
import torch.nn.functional
from e3nn import o3

from mace import modules, tools
from mace.data import default_mlxdm_2x_atomic_number_table, mlxdm_2x_polarizability_reference
from scripts.gpu_md import (
    System,
    estimate_piston_mass,
    init_maxwell_boltzmann,
    langevin,
    minimize_fire,
    npt_berendsen,
    npt_langevin_piston,
    read_xyz,
    velocity_verlet,
)


@pytest.fixture(name="tiny_model")
def tiny_model_fixture():
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        z_table = tools.AtomicNumberTable([1, 8])
        model = modules.MACE(
            r_max=3.0,
            num_bessel=6,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            interaction_cls_first=modules.interaction_classes[
                "RealAgnosticResidualInteractionBlock"
            ],
            num_interactions=2,
            num_elements=2,
            hidden_irreps=o3.Irreps("8x0e + 8x1o"),
            MLP_irreps=o3.Irreps("8x0e"),
            gate=torch.nn.functional.silu,
            atomic_energies=np.array([1.0, 3.0]),
            avg_num_neighbors=4.0,
            atomic_numbers=z_table.zs,
            correlation=2,
            radial_type="bessel",
        )
        yield model.eval()
    finally:
        torch.set_default_dtype(old_dtype)


def water_geometry():
    atomic_numbers = np.array([8, 1, 1])
    positions = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.757, 0.586, 0.0],
            [-0.757, 0.586, 0.0],
        ]
    )
    return atomic_numbers, positions


@pytest.fixture(name="tiny_combined_model")
def tiny_combined_model_fixture():
    """A small randomly-weighted macepbe0+macexdm combined potential, for
    exercising System's periodic/dispersion/stress codepaths without a real
    trained checkpoint."""
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        xdm_z_table = default_mlxdm_2x_atomic_number_table()
        n_elements = len(xdm_z_table)
        rng = np.random.RandomState(0)
        xdm_model = modules.AtomicXDMMACE(
            r_max=4.0,
            num_bessel=6,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
            interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
            num_interactions=2,
            num_elements=n_elements,
            hidden_irreps=o3.Irreps("8x0e + 8x1o"),
            MLP_irreps=o3.Irreps("8x0e"),
            avg_num_neighbors=5.0,
            atomic_numbers=xdm_z_table.zs,
            correlation=2,
            gate=modules.gate_dict["silu"],
            element_means=rng.rand(n_elements, 4) + 1.0,
            element_stds=rng.rand(n_elements, 4) * 0.1 + 0.1,
            num_xdm_targets=4,
        )
        sr_model = modules.MACE(
            r_max=4.0,
            num_bessel=6,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
            interaction_cls_first=modules.interaction_classes["RealAgnosticInteractionBlock"],
            num_interactions=2,
            num_elements=n_elements,
            hidden_irreps=o3.Irreps("8x0e + 8x1o"),
            MLP_irreps=o3.Irreps("8x0e"),
            atomic_energies=np.full(n_elements, -1.0),
            avg_num_neighbors=5.0,
            atomic_numbers=xdm_z_table.zs,
            correlation=2,
            gate=torch.nn.functional.silu,
        )
        disp_ref = mlxdm_2x_polarizability_reference(xdm_z_table)
        dispersion_energy = modules.XDMDispersionEnergy(
            alpha_free=disp_ref["alpha_free"], v_free=disp_ref["v_free"], cutoff=6.0
        )
        model = modules.MACEXDMDispersion(
            short_range_model=sr_model, xdm_model=xdm_model, dispersion_energy=dispersion_energy
        )
        yield model.eval()
    finally:
        torch.set_default_dtype(old_dtype)


def _cubic_lattice(a: float, reps: int, atomic_number: int):
    frac = np.array(
        [(i, j, k) for i in range(reps) for j in range(reps) for k in range(reps)],
        dtype=float,
    )
    cell = np.eye(3) * a * reps
    positions = frac * a
    atomic_numbers = np.full(positions.shape[0], atomic_number, dtype=np.int64)
    return atomic_numbers, positions, cell


def oxygen_box():
    """Small periodic simple-cubic lattice of oxygen atoms."""
    a = 3.0
    reps = 2
    frac = np.array(
        [(i, j, k) for i in range(reps) for j in range(reps) for k in range(reps)],
        dtype=float,
    )
    cell = np.eye(3) * a * reps
    positions = frac * a
    atomic_numbers = np.full(positions.shape[0], 8, dtype=np.int64)
    return atomic_numbers, positions, cell


def test_energy_forces_finite(tiny_model):
    atomic_numbers, positions = water_geometry()
    system = System(
        tiny_model, atomic_numbers, positions, pbc=(False, False, False), device="cpu"
    )
    energy, forces, _ = system.energy_forces()
    assert np.isfinite(energy)
    assert forces.shape == (3, 3)
    assert torch.isfinite(forces).all()


def test_forces_match_finite_difference(tiny_model):
    atomic_numbers, positions = water_geometry()
    system = System(
        tiny_model, atomic_numbers, positions, pbc=(False, False, False), device="cpu"
    )
    _, analytic_forces, _ = system.energy_forces()

    eps = 1e-4
    numeric_forces = np.zeros((3, 3))
    for i in range(3):
        for k in range(3):
            base = system.positions.clone()
            system.positions = base.clone()
            system.positions[i, k] += eps
            e_plus, _, _ = system.energy_forces()
            system.positions = base.clone()
            system.positions[i, k] -= eps
            e_minus, _, _ = system.energy_forces()
            system.positions = base
            numeric_forces[i, k] = -(e_plus - e_minus) / (2 * eps)

    np.testing.assert_allclose(
        analytic_forces.numpy(), numeric_forces, atol=1e-4, rtol=1e-3
    )


def test_minimize_fire_reduces_forces(tiny_model):
    atomic_numbers, positions = water_geometry()
    rng = np.random.default_rng(0)
    perturbed = positions + rng.normal(scale=0.3, size=positions.shape)

    system = System(
        tiny_model, atomic_numbers, perturbed, pbc=(False, False, False), device="cpu"
    )
    _, forces0, _ = system.energy_forces()
    fmax0 = forces0.abs().max().item()

    fmax_history = []
    minimize_fire(
        system,
        fmax=1e-6,
        steps=100,
        callback=lambda step, e, fmax: fmax_history.append(fmax),
    )

    assert fmax_history[-1] < fmax0
    assert fmax_history[-1] < 0.1


def test_velocity_verlet_conserves_energy(tiny_model):
    atomic_numbers, positions, cell = oxygen_box()
    system = System(
        tiny_model,
        atomic_numbers,
        positions,
        cell=cell,
        pbc=(True, True, True),
        device="cpu",
    )
    torch.manual_seed(0)
    init_maxwell_boltzmann(system, temperature_K=300.0, seed=0)

    total_energies = []

    def cb(step, e_pot, e_kin, temperature):
        total_energies.append(e_pot + e_kin)
        assert temperature >= 0.0

    velocity_verlet(system, dt_fs=0.5, n_steps=50, callback=cb)

    total_energies = np.array(total_energies)
    # Total energy should be conserved to well within 1% of its scale.
    assert total_energies.std() < 1e-2 * abs(total_energies.mean())


def test_langevin_zero_friction_matches_velocity_verlet(tiny_model):
    """At friction=0 the Langevin random kicks vanish and its coefficients
    reduce exactly to the velocity-Verlet half-step update, so the two
    integrators should produce identical trajectories."""
    atomic_numbers, positions, cell = oxygen_box()
    system_vv = System(
        tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
    )
    torch.manual_seed(0)
    init_maxwell_boltzmann(system_vv, temperature_K=300.0, seed=0)

    system_lgv = System(
        tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
    )
    system_lgv.velocities = system_vv.velocities.clone()

    velocity_verlet(system_vv, dt_fs=0.5, n_steps=20)
    langevin(
        system_lgv,
        dt_fs=0.5,
        n_steps=20,
        temperature_K=300.0,
        friction=0.0,
        fixcm=False,
        seed=1,
    )

    np.testing.assert_allclose(
        system_lgv.positions.numpy(), system_vv.positions.numpy(), atol=1e-10
    )
    np.testing.assert_allclose(
        system_lgv.velocities.numpy(), system_vv.velocities.numpy(), atol=1e-10
    )


def test_langevin_thermostats_towards_target_temperature(tiny_model):
    atomic_numbers, positions, cell = oxygen_box()
    system = System(
        tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
    )

    target_t = 300.0
    temperatures = []

    def cb(step, e_pot, e_kin, temperature):
        if step >= 200:
            temperatures.append(temperature)

    langevin(
        system,
        dt_fs=0.5,
        n_steps=1000,
        temperature_K=target_t,
        friction=0.05,
        seed=0,
        callback=cb,
    )

    assert all(np.isfinite(system.positions.numpy()).ravel())
    mean_t = np.mean(temperatures)
    assert 0.3 * target_t < mean_t < 3.0 * target_t


def test_neighbor_list_skin_rebuild(tiny_model):
    atomic_numbers, positions, cell = oxygen_box()
    system = System(
        tiny_model,
        atomic_numbers,
        positions,
        cell=cell,
        pbc=(True, True, True),
        device="cpu",
        skin=1.0,
    )
    system.positions = system.positions + 1e-4
    assert system.maybe_rebuild_neighbors() is False

    system.positions = system.positions + 10.0
    assert system.maybe_rebuild_neighbors() is True


def test_read_xyz_periodic(tmp_path):
    xyz_path = tmp_path / "test.xyz"
    xyz_path.write_text(
        "2\n"
        'Lattice="5.0 0.0 0.0 0.0 5.0 0.0 0.0 0.0 5.0" pbc="T T T"\n'
        "O 0.000000 0.000000 0.000000\n"
        "H 1.000000 0.000000 0.000000\n"
    )
    atomic_numbers, positions, cell = read_xyz(str(xyz_path))
    np.testing.assert_array_equal(atomic_numbers, [8, 1])
    np.testing.assert_allclose(positions, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(cell, np.eye(3) * 5.0)


def test_read_xyz_non_periodic(tmp_path):
    xyz_path = tmp_path / "test.xyz"
    xyz_path.write_text("1\ncomment\nH 0.0 0.0 0.0\n")
    atomic_numbers, positions, cell = read_xyz(str(xyz_path))
    np.testing.assert_array_equal(atomic_numbers, [1])
    np.testing.assert_allclose(positions, [[0.0, 0.0, 0.0]])
    assert cell is None


def test_combined_model_periodic_energy_forces_finite(tiny_combined_model):
    atomic_numbers, positions, cell = oxygen_box()
    system = System(
        tiny_combined_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
    )
    assert system._disp_edge_index is not None
    energy, forces, stress = system.energy_forces(compute_stress=True)
    assert np.isfinite(energy)
    assert torch.isfinite(forces).all()
    assert stress is not None and stress.shape == (1, 3, 3)


def test_combined_model_stress_requires_pbc(tiny_combined_model):
    atomic_numbers, positions = water_geometry()
    system = System(
        tiny_combined_model, atomic_numbers, positions, pbc=(False, False, False), device="cpu"
    )
    assert system._disp_edge_index is None
    with pytest.raises(ValueError):
        system.energy_forces(compute_stress=True)
    # Forces-only (no stress) must still work for a finite molecule.
    energy, forces, stress = system.energy_forces(compute_stress=False)
    assert np.isfinite(energy)
    assert stress is None


def test_combined_model_periodic_stress_matches_finite_difference(tiny_combined_model):
    # a=3.2 (not 3.0, as in oxygen_box()) deliberately avoids the exact
    # distance ties a=3.0 would create between several periodic images in
    # this small, highly symmetric cell -- those ties make the *neighbor
    # list itself* (a hard cutoff, unlike the model's smooth radial envelope)
    # discontinuous under an infinitesimal strain, which would wrongly look
    # like a finite-difference mismatch here even though nothing is actually
    # wrong with the energy/stress formula.
    atomic_numbers, positions, cell = _cubic_lattice(a=3.2, reps=2, atomic_number=8)
    system = System(
        tiny_combined_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
    )
    _, _, stress = system.energy_forces(compute_stress=True)
    volume = system.volume()

    # Perturb the same System's positions/cell directly (as
    # test_forces_match_finite_difference does for forces), instead of
    # rebuilding a fresh System/neighbor list per perturbation -- the
    # neighbor list is a discrete, non-strain-differentiable input (see
    # above), so it must be held fixed for the comparison to be meaningful;
    # System's own `rebuild_neighbors` is never called here.
    base_positions = system.positions.clone()
    base_cell = system.cell.clone()
    base_unit_shifts = system._unit_shifts.clone()
    base_disp_unit_shifts = (
        system._disp_unit_shifts.clone() if system._disp_unit_shifts is not None else None
    )

    def apply_strain(strain: torch.Tensor) -> None:
        # Connectivity (edge_index/unit_shifts) is frozen -- it's a discrete
        # input, not a differentiable function of strain -- but the
        # *cartesian* shifts derived from it must be recomputed from the new
        # (strained) cell, exactly as get_symmetric_displacement does
        # internally, or positions and shifts would disagree about the
        # geometry (shifts stale from the original cell).
        system.positions = base_positions @ strain
        system.cell = base_cell @ strain
        new_cell = system.cell
        system._shifts = base_unit_shifts @ new_cell
        if base_disp_unit_shifts is not None:
            system._disp_shifts = base_disp_unit_shifts @ new_cell

    eps = 1e-4
    for m, n in [(0, 0), (1, 1), (2, 2)]:
        strain = torch.eye(3, dtype=torch.float64)
        strain[m, n] += eps
        apply_strain(strain)
        e_plus, _, _ = system.energy_forces()

        strain[m, n] -= 2 * eps
        apply_strain(strain)
        e_minus, _, _ = system.energy_forces()

        apply_strain(torch.eye(3, dtype=torch.float64))

        numeric = (e_plus - e_minus) / (2 * eps)
        analytic = volume * stress[0, m, n].item()
        assert abs(numeric - analytic) < 1e-3 * max(1.0, abs(numeric)), (m, n, numeric, analytic)


def test_npt_berendsen_rejects_non_periodic_or_non_cubic(tiny_model):
    atomic_numbers, positions = water_geometry()
    system = System(tiny_model, atomic_numbers, positions, pbc=(False, False, False), device="cpu")
    with pytest.raises(ValueError):
        npt_berendsen(
            system, dt_fs=0.5, n_steps=1, temperature_K=300.0, friction=0.01,
            pressure_bar=1.0,
        )


def test_npt_berendsen_runs_and_adjusts_volume_towards_target(tiny_model):
    """A weak sanity check (not a convergence proof, given the short run a
    fast test needs): starting from an expanded, low-pressure box, the
    Berendsen barostat's volume should move in the direction that increases
    pressure back toward a much higher target, not away from it."""
    atomic_numbers, positions, cell = oxygen_box()
    # Expand the box well beyond equilibrium, so the configurational pressure
    # starts low/negative, and a high target pressure should drive it to
    # compress back down.
    expand = 1.15
    system = System(
        tiny_model,
        atomic_numbers,
        positions * expand,
        cell=cell * expand,
        pbc=(True, True, True),
        device="cpu",
    )
    torch.manual_seed(0)
    init_maxwell_boltzmann(system, temperature_K=300.0, seed=0)
    volume0 = system.volume()

    volumes = []

    def cb(step, e_pot, e_kin, temperature, pressure_bar, volume):
        volumes.append(volume)

    npt_berendsen(
        system,
        dt_fs=0.5,
        n_steps=200,
        temperature_K=300.0,
        friction=0.05,
        pressure_bar=50000.0,  # a large target pressure to force compression
        compressibility_bar=4.57e-5,
        taup_fs=100.0,
        seed=0,
        callback=cb,
    )

    assert all(np.isfinite(system.positions.numpy()).ravel())
    assert all(np.isfinite(system.cell.numpy()).ravel())
    # The box should have shrunk (or at least not grown) under the large
    # target pressure relative to where it started.
    assert volumes[-1] < volume0


def test_estimate_piston_mass_scales_as_expected(tiny_model):
    atomic_numbers, positions, cell = oxygen_box()
    system = System(tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu")
    w1 = estimate_piston_mass(system, temperature_K=300.0, period_fs=200.0)
    w2 = estimate_piston_mass(system, temperature_K=300.0, period_fs=400.0)
    assert w1 > 0.0
    # W ~ period^2, so doubling the period should roughly quadruple it.
    np.testing.assert_allclose(w2 / w1, 4.0, rtol=1e-10)


def test_npt_langevin_piston_rejects_non_periodic_or_non_cubic(tiny_model):
    atomic_numbers, positions = water_geometry()
    system = System(tiny_model, atomic_numbers, positions, pbc=(False, False, False), device="cpu")
    with pytest.raises(ValueError):
        npt_langevin_piston(
            system, dt_fs=0.5, n_steps=1, temperature_K=300.0, friction=0.01,
            pressure_bar=1.0,
        )


def test_npt_langevin_piston_runs_and_adjusts_volume_towards_target(tiny_model):
    """Weak sanity check, matching the Berendsen NPT test: starting from an
    expanded box (low/negative configurational pressure), a large target
    pressure should drive the piston to compress the box, not expand it."""
    atomic_numbers, positions, cell = oxygen_box()
    expand = 1.15
    system = System(
        tiny_model,
        atomic_numbers,
        positions * expand,
        cell=cell * expand,
        pbc=(True, True, True),
        device="cpu",
    )
    torch.manual_seed(0)
    init_maxwell_boltzmann(system, temperature_K=300.0, seed=0)
    volume0 = system.volume()

    volumes = []
    temperatures = []

    def cb(step, e_pot, e_kin, temperature, pressure_bar, volume):
        volumes.append(volume)
        if step >= 100:
            temperatures.append(temperature)

    npt_langevin_piston(
        system,
        dt_fs=0.5,
        n_steps=300,
        temperature_K=300.0,
        friction=0.05,
        pressure_bar=5000.0,  # elevated, but not so extreme it risks a runaway
        # piston on an *untrained*, randomly-weighted test model with no real
        # restoring force far from its (meaningless) training distribution.
        piston_period_fs=500.0,  # heavy/slow piston
        piston_friction=0.1,  # strongly damped, close to overdamped
        seed=0,
        callback=cb,
    )

    assert all(np.isfinite(system.positions.numpy()).ravel())
    assert all(np.isfinite(system.cell.numpy()).ravel())
    # Averaging over the tail damps out the piston's own oscillation/noise,
    # which (unlike Berendsen) this barostat is expected to have.
    tail_mean_volume = np.mean(volumes[-100:])
    assert tail_mean_volume < volume0
    # The atom thermostat should still keep the system near the target
    # temperature despite the extra piston coupling.
    mean_t = np.mean(temperatures)
    assert 0.3 * 300.0 < mean_t < 3.0 * 300.0


def test_npt_langevin_piston_explicit_mass_matches_derived_default(tiny_model):
    """Passing `piston_mass` explicitly should behave identically to the
    value `estimate_piston_mass`/`piston_period_fs` would have derived,
    given the same seed -- i.e. the two code paths produce the same math,
    not just "both run without crashing"."""
    atomic_numbers, positions, cell = oxygen_box()

    def run(piston_mass=None, piston_period_fs=200.0):
        system = System(
            tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"
        )
        torch.manual_seed(0)
        init_maxwell_boltzmann(system, temperature_K=300.0, seed=0)
        npt_langevin_piston(
            system, dt_fs=0.5, n_steps=20, temperature_K=300.0, friction=0.05,
            pressure_bar=1.0, piston_mass=piston_mass, piston_period_fs=piston_period_fs,
            piston_friction=0.02, seed=0,
        )
        return system.positions.clone(), system.cell.clone()

    w = estimate_piston_mass(
        System(tiny_model, atomic_numbers, positions, cell=cell, pbc=(True, True, True), device="cpu"),
        temperature_K=300.0, period_fs=200.0,
    )
    pos_a, cell_a = run(piston_mass=None, piston_period_fs=200.0)
    pos_b, cell_b = run(piston_mass=w)
    np.testing.assert_allclose(pos_a.numpy(), pos_b.numpy(), atol=1e-12)
    np.testing.assert_allclose(cell_a.numpy(), cell_b.numpy(), atol=1e-12)
