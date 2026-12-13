"""OlaLeaf - restoration and analysis of Sri Lankan palm-leaf (ola / puskola) manuscripts.

Modules
  synth     synthetic damaged leaves with ground truth
  geometry  leaf detection, deskew, crop
  enhance   grey conversion, illumination/stain correction, denoising, contrast
  fourier   spectrum, low/high-pass, automatic notch filtering of leaf veins
  damage    binding-hole and crack detection, inpainting
  binarize  Otsu, iterative, Niblack, Sauvola, Wolf, adaptive mean (from scratch)
  layout    morphological clean-up, line / word / glyph segmentation
  metrics   F-measure, PSNR, DRD, NRM, IoU
  pipeline  the complete configurable pipeline
"""
__version__ = "1.0.0"
from .pipeline import Params, run  # noqa: F401
