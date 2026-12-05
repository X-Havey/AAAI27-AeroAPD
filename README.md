# AeroAPD

**Bridging Geometry and Parameters: Asymmetric Prior Distillation for Aerodynamic Operator Learning**  
AAAI 2027 · School of Informatics, Xiamen University

Han Xiao<sup>∗</sup>, Zhenzhong Wang<sup>∗</sup>, Yujiao Yang, Chunhe Liu, Min Jiang<sup>†</sup>  
<sup>∗</sup>Equal contribution · <sup>†</sup>Corresponding author

[Core interaction](apd/interaction.py) · [Full model](apd/model.py) · [Appendix](Appendix.pdf)

AeroAPD predicts aerodynamic fields from surface geometry and design or operating parameters. Each geometry token first retrieves the parameters relevant to it. In the reverse direction, each parameter token pools aligned and complementary geometry features. The model removes the aligned component from the complementary summary and uses the residual to update that parameter token.

![AeroAPD encodes surface geometry and parameters, exchanges information in two directions, and decodes pressure, wall shear stress, and velocity.](framework.png)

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

For AirfRANS, use `AerodynamicOperator(grid_shape=(1, 128, 256))` and `apd.decode_airfrans` to recover the four output fields. Appendix D describes input preparation for both datasets.
