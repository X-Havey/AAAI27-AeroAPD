# Bridging Geometry and Parameters
**Asymmetric Prior Distillation for Aerodynamic Operator Learning · AAAI 2027**

Han Xiao<sup>∗</sup>, Zhenzhong Wang<sup>∗</sup>, Yujiao Yang, Chunhe Liu, Min Jiang<sup>†</sup>  
School of Informatics, Xiamen University · ∗Equal contribution · †Corresponding author

[Architecture](#architecture) · [Usage](#usage) · [Appendix](Appendix.pdf) · [Citation](#citation)

How does a change in a design parameter affect the flow around a particular shape? Each surface token first retrieves the parameters relevant to it. In the reverse direction, each parameter token retrieves two summaries of the conditioned geometry. It uses their projection residual to adjust how that parameter enters the field prediction.

## Architecture

| Stage | Operation | Implementation |
| --- | --- | --- |
| Surface encoding | Dynamic graph features at 20 and 40 neighbors, pooled into 12 geometry tokens | [geometry.py](apd/geometry.py) |
| Parameter encoding | A 23-entry vector is padded to 24, arranged on a 2 × 3 × 4 grid, and lifted by a three-layer Tucker Fourier operator into features for 96 tokens | [fields.py](apd/fields.py) |
| Parameter-to-geometry conditioning | Each geometry query retrieves parameter values by scaled dot-product attention and updates its token through a residual connection, Eq. (1) | [interaction.py](apd/interaction.py) |
| Geometry-to-parameter distillation | Cosine alignment defines two weighted pools, Eq. (2). The projection residual, Eq. (3), controls the scale and shift of each normalized parameter token | [interaction.py](apd/interaction.py) |
| Spatial decoding | Separate token means initialize a learned spatial grid. A four-layer Fourier operator and two residual refinement blocks produce seven field channels | [fields.py](apd/fields.py) |

For parameter token $i$, the two pools use $\beta_{ij}$ and $(1-\beta_{ij})/(N_g-1)$ over geometry tokens $j$. Each pool has its own value and output maps. With $e_i^+$ the aligned summary and $e_i^-$ the complementary candidate, the modulation network receives

$$
r_i = e_i^- - \langle e_i^-, \hat e_i^+ \rangle \, \hat e_i^+ .
$$

A candidate parallel to the aligned summary yields zero residual. An orthogonal candidate passes through unchanged. The aligned branch receives gradients from field reconstruction through this projection.

## Usage

From the repository root, install the dependencies with Python 3.12.

```bash
python -m pip install -r requirements.txt
```

### Run the token interaction

The interaction takes two sequences of the same feature width and preserves both token counts. The published model uses width 1,024. This smaller example runs on CPU.

```python
import torch
from apd import AsymmetricPriorDistillation

interaction = AsymmetricPriorDistillation(width=64).eval()
geometry = torch.randn(2, 12, 64)
parameters = torch.randn(2, 96, 64)

with torch.inference_mode():
    geometry_out, parameters_out = interaction(geometry, parameters)
assert geometry_out.shape == geometry.shape
assert parameters_out.shape == parameters.shape
```

### Predict a field

The full operator accepts a prepared surface and parameter vector. This forward pass uses synthetic inputs and randomly initialized weights.

```python
import torch
from apd import AerodynamicOperator

model = AerodynamicOperator().eval()
surface = torch.randn(1, 3, 10_000)
parameters = torch.randn(1, 23)

with torch.inference_mode():
    fields = model(surface, parameters)
assert fields.shape == (1, 7, 32, 64, 96)
pressure, wall_shear_stress, velocity = fields.split((1, 3, 3), dim=1)
```

**DrivAerNet++.** Supply 10,000 surface points centered at their centroid and scaled by their maximum radial distance. Standardize the 23 design and operating parameters using training-set statistics. The decoder initializes an 8 × 16 × 24 grid and predicts on a 32 × 64 × 96 lattice in vertical, lateral, streamwise order. Outputs follow the normalized target convention. To recover physical units, apply the training-set standard deviation and mean per channel. Each field is evaluated on its own valid cells, including wall-supported cells for WSS.

**AirfRANS.** Use `AerodynamicOperator(grid_shape=(1, 128, 256))` with 1,024 surface points. Place the two Cartesian freestream velocity components in the first two slots of the shared parameter vector and set the other 21 to zero. Planar coordinates use a zero third coordinate. The seven output slots follow Appendix D.2. Call `apd.decode_airfrans(fields)` to obtain a tensor of shape `(B, 4, 1, 128, 256)` in the order $U_x, U_y, p, \nu_t$. The three viscosity slots contribute their mean.

The [appendix](Appendix.pdf) gives the aggregation analysis (§A), token-level analysis (§B), supplementary field comparisons and ablations (§C), dataset representations (§D), and architectural hyperparameters (§E).

## Citation

```bibtex
@inproceedings{xiao2027bridging,
  title     = {Bridging Geometry and Parameters: Asymmetric Prior Distillation for Aerodynamic Operator Learning},
  author    = {Xiao, Han and Wang, Zhenzhong and Yang, Yujiao and Liu, Chunhe and Jiang, Min},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
