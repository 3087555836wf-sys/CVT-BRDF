# Provenance and third-party notices

The paper authors report training the CVT checkpoints used for evaluation. The full model definition is adapted from the team's experimental source, including the convolution and attention blocks. This does not identify the owner of every inherited implementation. No ownership of contributions from other researchers is asserted. Training, deterministic evaluation, channel, rendering and aggregation entry points were reorganized for portability. Do not assume the new Python file sizes are those of the archived receiver.

The [LICENSE](LICENSE) permits anyone to download, keep local copies, and run the unmodified code to reproduce the paper’s results for noncommercial research or education, without case-by-case approval. It does not permit source-code modification, redistribution, or commercial use. Model checkpoints require separate authorization. No third-party baseline implementation, measured table, mesh, lighting image, renderer executable, plugin or paper is included. The serialized file lengths and numerical extracts are not a transfer of rights in the upstream assets.

## External resources

- MERL: [database](https://www.merl.com/research/downloads/BRDF/), [Zenodo v1](https://zenodo.org/records/8101681), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Credit Matusik, Pfister, Brand and McMillan, "A Data-Driven Reflectance Model" (2003). Check terms for the particular version used. Do not assume permission for every derivative artifact.
- RGL: [downloads](https://rgl.epfl.ch/materials/), [terms](https://rgl.epfl.ch/pages/lab/material-database). Dupuy and Jakob, [An Adaptive Parameterization for Efficient Material Acquisition and Rendering](https://doi.org/10.1145/3272127.3275059). Check the individual record, including any exception to the default CC0 terms. The license of a separate conversion program is not the data license.
- [Mitsuba](https://www.mitsuba-renderer.org/), [Stanford scanning repository](https://graphics.stanford.edu/data/3Dscanrep/) and [light probes](https://www.pauldebevec.com/Probes/) are external resources. Consult each provider before redistribution. The scene description is an adapted experiment template, not a licensed copy of those assets.
- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [NumPy](https://numpy.org/doc/stable/license.html), [einops](https://github.com/arogozhnikov/einops/blob/main/LICENSE) and optional [OpenCV](https://opencv.org/license/) are installed separately. No wheels or shared libraries are distributed.

## Comparator references

Use the manuscript's method labels rather than assuming upstream implementations generated these records. These are literature pointers, not a guarantee that historical adapters correspond to a particular upstream commit. Source revisions and redistribution permission for the six comparator implementations are not established by this package.

| Table label | Paper reference |
|---|---|
| Deep | [DeepBRDF](https://diglib.eg.org/items/c821d601-5e5f-4241-8241-de7e9e39c654) |
| NP | [A compact representation of measured BRDFs using neural processes](https://doi.org/10.1145/3490385) |
| SN | [Hyper-SNBRDF](https://doi.org/10.1109/3DV62453.2024.00068) is the manuscript citation; local channel-wise adaptation is not certified upstream code. |
| Hyper | [Hypernetworks for generalizable BRDF representation](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09712.pdf) |
| Additive | [On Neural BRDFs](https://openaccess.thecvf.com/content/WACV2025/html/Hofherr_On_Neural_BRDFs_A_Thorough_Comparison_of_State-of-the-Art_Approaches_WACV_2025_paper.html); the full-domain adaptation is a separate local setting. |
| Fre | [FreNBRDF](https://peterhuistyping.github.io/FreNBRDF/); the measured configuration uses the fixed-sampling export. |

To compare an independently obtained baseline, freeze its source revision, data preprocessing, checkpoint, payload, receiver files and evaluation domain. Feed its own decoded predictions into the same metrics. Do not relabel such a run as an archived measurement.
