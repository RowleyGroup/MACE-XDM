# Trained models

`xdm_element.model`: MACEXDM (AtomicXDMMACE), which predicts the XDM moments
<M1^2>, <M2^2>, <M3^2> and the effective volume of each atom; `MACEXDMDispersionCalculator`
turns them into the XDM dispersion energy. md5 c9756cd74f95.

`mace-pbe0_2_s2.model`: MACEPBE0, the short-range (electronic) MACE model trained on the
ANI-2x-derived PBE0/aug-cc-pVTZ data used for ANIPBE0-2x (r_cut 5.0 Angstrom, 2 interaction
blocks, 128 channels, L_max 2, 1,408,656 parameters, float64). It predicts the PBE0 energy
without dispersion; combine it with an XDM dispersion model:

```python
import torch
torch.set_default_dtype(torch.float64)   # the weights are float64
from mace.calculators import MACECalculator, MACEXDMDispersionCalculator

bare = MACECalculator(model_paths="models/mace-pbe0_2_s2.model", device="cuda")
composite = MACEXDMDispersionCalculator(
    short_range_model_path="models/mace-pbe0_2_s2.model",
    xdm_model_path="models/xdm_element.model",
    device="cuda",
)
```

The default dispersion damping is Becke-Johnson. Pass `damping="z"` to
`MACEXDMDispersionCalculator` for XDM(Z) damping (default parameter: PBE0/aug-cc-pVTZ).

Pair dispersion energies are switched smoothly to zero between 9.24 and 14 Angstrom, as in
MLXDM2. Pass `switching=False` to truncate at 14 Angstrom instead, which was the behaviour
before this option was added.

md5 (first 12 hex digits): mace-pbe0_2_s2.model d339e1074ba0, xdm_element.model c9756cd74f95.
