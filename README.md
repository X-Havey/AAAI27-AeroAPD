# AeroAPD

**Bridging Geometry and Parameters: Asymmetric Prior Distillation for Aerodynamic Operator Learning**  
AAAI 2027 · School of Informatics, Xiamen University

Han Xiao<sup>∗</sup>, Zhenzhong Wang<sup>∗</sup>, Yujiao Yang, Chunhe Liu, Min Jiang<sup>†</sup>  
<sup>∗</sup>Equal contribution · <sup>†</sup>Corresponding author

[Core interaction](apd/interaction.py) · [Full model](apd/model.py) · [Appendix](#appendix)

## Motivation

A car’s rear slant appears both in its surface geometry and as a design parameter, so combining the inputs directly can give that feature too much weight and obscure local details that matter for the flow. AeroAPD lets each surface region draw on the parameters that describe it, then refines each parameter with shape details it does not already capture.

[![Single- and dual-input RMSE for pressure, wall shear stress, and velocity across seven baselines.](motivation.svg)](motivation.svg)

## How AeroAPD works

Each surface token first selects the design parameters most relevant to it. In the other direction, each parameter token uses the current shape to refine its representation. It pools complementary geometry features and removes the component already captured by aligned features. The decoder uses both sets of updated tokens to predict the flow fields.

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
