# Trained models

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
    xdm_model_path="xdm_element.model",
    device="cuda",
)
```

Finite molecules only (no periodic boundary conditions).

md5 d339e1074ba0 (first 12 hex digits).
