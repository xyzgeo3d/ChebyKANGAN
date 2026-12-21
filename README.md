# ChebyKANGAN

ChebyKANGAN maps burned areas from a single post-fire, 12-band Sentinel-2 image. A learnable fourth-degree Chebyshev transform combines spectral information across bands before a U-Net predicts a burn probability for each pixel.

During training, four auxiliary heads learn to locate the fire perimeter at different decoder resolutions. A conditional PatchGAN critic scores image–mask pairs using either the reference mask or the model prediction. At inference, the generator alone produces the probability map.

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Times New Roman, serif","primaryColor":"#ffffff","primaryTextColor":"#111111","primaryBorderColor":"#555555","lineColor":"#555555"}}}%%
flowchart TD
    I[12-band Sentinel-2 image] --> S[Chebyshev spectral transform]
    S --> U[U-Net encoder and decoder]
    U --> M[Burn probability map]
    U -.-> B[Four boundary heads for training]
    I -.-> D[PatchGAN critic for training]
    M -.-> D
    R[Reference mask] -.-> D
```

## Example forward pass

The PyTorch implementation is in [chebykangan.py](chebykangan.py). Input bands must be percentile-scaled to the range 0–1, with image height and width divisible by 16. This example checks the output shape with random input and initial weights. Trained weights are not included.

```python
import torch
from chebykangan import ChebyKANGAN

model = ChebyKANGAN().eval()
image = torch.rand(1, 12, 128, 128)
with torch.inference_mode():
    logits, _ = model(image)
    burn_probability = logits.sigmoid()  # shape: (1, 1, 128, 128)
```


## Example from a held-out fire scene

![Marmaris-2 Sentinel-2 composite, reference burned area and ChebyKANGAN prediction shown side by side](marmaris-2.png)

Marmaris-2, Türkiye. The left panel combines shortwave infrared, near-infrared and red channels. Teal marks burned pixels in the reference (centre) and prediction (right). The prediction comes from seed 3, the run with the median mean F1 across the three Turkish test scenes. Pixel-level F1 on this scene was 92.98%.


## California test patch comparison

![CaBuAr satellite composite, reference mask and predictions from four models](cabuar-comparison.png)

CaBuAr patch `dfe332c3-56d3-481b-be9d-768d73e795e3_8`, held-out fold 3, seed 1 for all models. Teal denotes burned pixels. Pixel F1 was 94.53% for ChebyKANGAN, 25.61% for SegFormer-B3, 4.75% for U-Net R18 and 28.97% for 12-band Prithvi-EO-2.0.

This example was selected to illustrate a favorable case. Across the five test folds, 164 patches had at least 1% reference burn cover and a ChebyKANGAN F1 of at least 80% at seed 1. Of these, the illustrated patch had the largest F1 lead over the strongest of the three comparators on that patch. The scores describe this patch only.


### Second California test patch

![Second CaBuAr patch with Sentinel-2 composite, reference mask and predictions from four models](cabuar-comparison-2.png)

CaBuAr patch `a292ccf2-43c1-45a2-b92b-8602fa22d4ca_7`, held-out fold 2, seed 1 for all four models. Teal marks burned pixels. On this patch, ChebyKANGAN reached 89.11% pixel F1, followed by U-Net R18 (72.01%), SegFormer-B3 (66.19%) and 12-band Prithvi-EO-2.0 (50.72%).

The first example’s fold and event ID were excluded. Of the 132 remaining patches that met the same burn-cover and F1 thresholds, this patch had the largest ChebyKANGAN lead over its strongest comparator.
