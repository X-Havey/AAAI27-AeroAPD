# AeroAPD

**Bridging Geometry and Parameters: Asymmetric Prior Distillation for Aerodynamic Operator Learning**  
AAAI 2027 · School of Informatics, Xiamen University

Han Xiao<sup>∗</sup>, Zhenzhong Wang<sup>∗</sup>, Yujiao Yang, Chunhe Liu, Min Jiang<sup>†</sup>  
<sup>∗</sup>Equal contribution · <sup>†</sup>Corresponding author

[Core interaction](apd/interaction.py) · [Full model](apd/model.py) · [Appendix](#appendix)

## Motivation

When a baseline lacks an effective way to combine geometry and design parameters, giving it both inputs can make its predictions worse. AeroAPD uses design parameters to guide local surface features and draws on complementary geometric information.

[![Single- and dual-input RMSE for pressure, wall shear stress, and velocity across seven baselines.](motivation.svg)](motivation.svg)

## How AeroAPD works

Surface tokens query parameter tokens through cross-attention. For each parameter token, cosine similarity defines two sets of pooling weights over the updated surface tokens. The model removes the projection of the complementary summary onto the aligned summary, then uses the residual to scale and shift the parameter token. The decoder maps both token sets to flow fields.

[![AeroAPD architecture showing parameter-to-geometry attention, geometry-to-parameter projection residuals, and the field decoder.](framework.png)](framework.png)

## Quick start

With Python 3.12, run `python -m pip install -r requirements.txt` from the repository root. This example runs the DrivAerNet++ model with random weights and synthetic inputs.

```python
import torch
from apd import AerodynamicOperator

model = AerodynamicOperator().eval()
surface = torch.randn(1, 3, 10_000)
parameters = torch.randn(1, 23)

with torch.inference_mode():
    fields = model(surface, parameters)  # (1, 7, 32, 64, 96)
pressure, wall_shear_stress, velocity = fields.split((1, 3, 3), dim=1)
```

For AirfRANS, use `AerodynamicOperator(grid_shape=(1, 128, 256))` and `apd.decode_airfrans` to recover the four output fields.

## Appendix

The appendix will be uploaded here.
