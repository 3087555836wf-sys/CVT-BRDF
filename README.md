# CVT-BRDF

**CVT-BRDF: Low-Cost, Robust Compression and Transfer of Measured BRDFs for Consumer Electronics**

吴祖扬 (Tsu-Yang Wu), 王放 (Fang Wang), 王宏 (Hong Wang), 萨鲁·库马里 (Saru Kumari), 张福泉 (Fuquan Zhang)

## Code availability and scope

This repository contains the CVT-BRDF implementation for the seven-dimensional configuration reported in the paper, code for receiver-side simulations with Gaussian and sparse impulsive interference, evaluation utilities, and archived numerical records. It supports inspection of the method, synthetic smoke testing, and replay of the reported table calculations. It is not a turnkey reproduction package: pretrained checkpoints and measured BRDF inputs are not distributed, and full model evaluation requires those external materials. The interference results come from controlled simulations; the paper does not claim testing over a physical noisy communication link.

The repository is publicly viewable. The [research reproduction permission](LICENSE) lets anyone download the code, keep local copies, and run the unmodified code to reproduce the paper’s results for noncommercial research or education, without requesting individual approval. It does not authorize source-code modification, redistribution, or commercial use, and it is not an OSI-approved open-source license. Dataset, checkpoint, dependency, and third-party asset terms remain separate; see [NOTICE.md](NOTICE.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Abstract

Capturing view- and light-dependent appearance on resource-constrained consumer devices using measured bidirectional reflectance distribution functions (BRDFs) is limited by high transmission and storage costs and sensitivity to code corruption. In particular, an error in a single component of a compact representation may distort the appearance across multiple regions of an object. To jointly address payload compactness, receiver storage limits, and error resilience, we propose CVT-BRDF (Convolutional Volumetric Transformer for BRDF), a low-cost, robust compression and transfer method. CVT-BRDF encodes each measured BRDF into a low-dimensional material code and trains a shared decoder to recover the reflectance table from slightly perturbed codes. Experiments show a table-to-code ratio of about 624,857:1 (28 bytes per material), a 2.641 MB receiver footprint (92.5% below the five-baseline average), and 53.2% lower mean error across eight Gaussian and impulsive interference settings.

## Implementation and evaluation

This repository packages the seven-dimensional CVT-BRDF experiment for portable execution. It includes the model, training and evaluation code, receiver-side simulations, and archived results for Tables 1 and 2. See [NOTICE.md](NOTICE.md) for asset and distribution restrictions. [Validation options](REPRODUCIBILITY.md) describe what requires private assets.

The encoder represents each measured isotropic BRDF with seven float32 values (**28 bytes** before framing). A shared decoder reconstructs the reflectance table at the receiver. The paper tests reconstruction of the same 151 materials used during training, not generalization to unseen materials or transmission over a physical noisy link.

## Reproduce the paper tables

| Task | Command | Inputs |
| --- | --- | --- |
| Recalculate Tables 1 and 2 | `python -m cvt_brdf.tables` | Included numerical records |
| Test encoding, transfer and decoding | `python -m cvt_brdf.demo` | Generated synthetic input and random weights |
| Run the validation suite | `python -m unittest discover -s tests -v` | Included tests and records |

The table calculation aggregates existing measurements. Full inference requires the original checkpoint and measured inputs. See [the evaluation protocol](PROTOCOL.md) and [external assets](DATA.md) for the exact requirements. No pretrained weights, measured BRDF tables or third-party assets are distributed here.

## Start without data, weights or a GPU

Use Python 3.12. From the repository root, create a virtual environment, activate it, then install the package. For a specific GPU build, install the matching PyTorch wheel first using [PyTorch's installer](https://pytorch.org/get-started/locally/). The core paths also work on CPU.

```sh
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m unittest discover -s tests -v
python -m cvt_brdf.demo
python -m cvt_brdf.tables
```

The demo uses a synthetic constant table and temporary random parameters. It checks serialization, deterministic inference, simulated channels and reconstruction, then removes its temporary files. It is not a paper measurement. The last command aggregates historical numeric records and needs no weights. See [results/README.md](results/README.md) for provenance and limits. Run from the checkout root to locate results. A Conda alternative is `conda env create -f environment.yml` followed by `conda activate cvt-brdf` and the package installation above.

## What the model computes

A measured table is a 3 x 180 x 90 x 90 tensor in RGB, difference azimuth, difference elevation and half elevation order. The encoder uses log1p(x + 1e-6), grouped 3D patches of size 3 x 18 x 18, local convolution, three learned position tables and two-head linear attention at width 64. The first of 1,500 spatial rows produces the mean and log variance. There is no encoder CLS row and no averaging over rows.

Training samples a code using the reparameterization trick. Evaluation sends only the mean. The decoder broadcasts its projected code over a 36 x 18 x 18 grid, adds positions and prepends seven shared registers. It discards the registers after attention, refines the volume, upsamples and pools to the target shape. Recovery applies ReLU(expm1(v) - 1e-6). The raw model forward samples even in evaluation mode. Use the deterministic wrapper in `codec.py` for all paper inference.

## Inputs and checkpoints

Obtain the [MERL collection](https://www.merl.com/research/downloads/BRDF/) and [RGL measurements](https://rgl.epfl.ch/materials/) under their respective terms. Keep the frozen files outside the checkout. See [Data and external assets](DATA.md). The 51 RGL inputs are already resampled measured tables, **not** raw BSDF files with a new extension. Their upstream conversion is not bundled. The loader verifies all 151 input digests for collection runs.

The research team trained CVT7. Pretrained checkpoints are **not included or hosted here**. There is no automatic download. Exact model evaluation requires a separately authorized state dictionary matching [the recorded hashes](cvt_brdf/codec.py). Use only trusted files. An unrecognized digest is rejected unless you explicitly pass `--local` for your own experiment. A new training run does not establish identity with the frozen checkpoint. This distribution targets only CVT7.

## Commands

Use new output paths. Examples assume the dataset root is `data` and your authorized seven-dimensional state dictionary is `weights/cvt7.pt`.

```sh
# Optional new training run. Not needed for replay or inference.
python -m cvt_brdf train data runs/new --d 7 --device cuda

# Encode a table, send only the raw update, and recover the measured grid.
python -m cvt_brdf encode data/brdfs/alum-bronze.binary update.f32 --weights weights/cvt7.pt
python -m cvt_brdf decode update.f32 recovered.binary --weights weights/cvt7.pt
python -m cvt_brdf compare data/brdfs/alum-bronze.binary recovered.binary

# A standalone receiver can instead load the decoder only.
python -m cvt_brdf.receiver extract weights/cvt7.pt decoder.pt
# Replace DIGEST with the SHA-256 printed by extract, verified on the sender.
python -m cvt_brdf.receiver restore decoder.pt received.binary --sha256 DIGEST --code update.f32

# Full valid-domain quality; export tables only when required for rendering.
python -m cvt_brdf quality data runs/clean --weights weights/cvt7.pt --export
python -m cvt_brdf interference data runs/gaussian --kind gaussian --weights weights/cvt7.pt
python -m cvt_brdf interference data runs/bg --kind bg --weights weights/cvt7.pt
```

For CUDA evaluation set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before Python starts. Prefer CPU for the reference encoder. CUDA kernels and library versions can change rounding; compare the exported code hashes before claiming a matched run. Raw codes are not normalized for ordinary file transfer. The normalization in the simulator is specific to the interference study.

The training entry uses 15,000 epochs, shuffled batches of at most 16 tables, AdamW at 0.001, gradient norm clipping at 1 and a single masked RMS-LogE loss with a 0.001 offset. No KL loss or scheduler is added. The historical seed is 2025. Training uses the shared first-table mask. Full quality uses each reference's valid domain. Neither uses the 8,192-direction interference subsample.

## Rendering and image evaluation

Install `requirements-render.txt` for EXR reading. Supply the original Mitsuba 0.6-compatible executable with the measured-table BSDF, mesh and environment map. Generic Mitsuba 3 is not a drop-in replacement.

```sh
python -m cvt_brdf.bunny mitsuba bunny_10k.obj stpeters_probe_latlong.exr data runs/clean runs/bunny
python -m cvt_brdf images runs/bunny/alum-bronze-gt.exr runs/bunny/alum-bronze-cvt.exr
```

The seven-material list is in `configs/bunny.json` inside the package. The default scene uses a single worker, 1,024 samples per pixel and 224 x 224 float32 RGB EXRs. Peak PSNR uses each reference's maximum linear RGB value for all methods. The color metric uses the original linear-to-ITP mapping, including the assumed luminance scale of 179, not an instrument calibration. Compare paired linear frames, not display PNGs. The illustrative alumina image is not part of the seven. The gear is a separate qualitative example, not an input to either table.

## Receiver accounting

The historical receiver comprises a decoder state dictionary, model source, receiver logic and configuration. Its shared footprint is 2,640,737 bytes (decimal MB). The original sender model is not part of that sum. The new extracted state file may serialize differently. For the historical four-file layout use `python -m cvt_brdf cost RECEIVER_DIR UPDATE_FILE`. This checks the code against the original configuration. It does not measure network traffic, RAM, headers or installation size.

## Data behind the tables

| CVT7 | Reference |
|---|---:|
| Full-domain RMS-LogE, 151 materials | 0.5213 |
| Bunny mean PSNR / mean color difference, seven materials | 48.10 dB / 1.650 |
| Gaussian RMS-LogE at -30 / -20 / -10 / 0 dB | 0.5271 / 0.5446 / 0.7566 / 1.8659 |
| Impulsive RMS-LogE at the same levels | 0.5261 / 0.5441 / 0.7289 / 1.2721 |

Each channel run includes the background-only baseline. Seeds are 2026 through 2030. The Gaussian table uses 755 pairs; the impulsive table uses the fixed 745 matched keys at all levels including baseline. Average seeds within each material first. Read [the protocol](PROTOCOL.md) before comparing results. Aggregation of prior records is different from rerunning the neural models.

## Citation

Tsu-Yang Wu, Fang Wang, Hong Wang, Saru Kumari, Fuquan Zhang. "CVT-BRDF: Low-Cost, Robust Compression and Transfer of Measured BRDFs for Consumer Electronics." Manuscript. Cite the exact software revision used alongside the manuscript. No publication identifier is assigned here.

## Scope

The package provides CVT training, coding, receiver recovery, simulation, metrics, a bunny rendering driver and table calculations. Baseline entries are numerical evidence, not redistributed implementations. Private checkpoints, measured tables, third-party rendering assets and the original renderer are not in this repository. See [NOTICE.md](NOTICE.md) for links, licensing and outstanding dependencies.

## Frozen state dictionaries

| Configuration | Full checkpoint SHA-256 |
|---|---|
| CVT7 | `136a9a6c607282cbcc47a65b06da426ca5f4a07b2a794ffd4aebeb38e04eb7ff` |


## Validation and troubleshooting

- See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for receipt matching, input validation, frozen populations and limits.
- In a CPU environment, `python -m cvt_brdf.verify weights/cvt7.pt` verifies receiver extraction and a synthetic calculation with the real weights. It fails if a different state dictionary is supplied.
- To test the receiver from only a 28-byte update, install the same package on a separate machine and copy the extracted receiver and code file. Verify the decoder digest independently. Do not send the encoder with each update.
- For evaluation after training pass `--local` only for a trusted checkpoint created outside the paper experiment. Do not rename a local run to make it appear to be a published measurement.
- For a summary, inspect records.csv and summary.csv. Run `python -m cvt_brdf.receipts runs/gaussian/records.csv` on the exact CVT7 Gaussian evaluation to check received inputs against archived hashes.
- Successful table replay does not mean the measured inputs or full baselines are installed. See [the archived record notes](results/README.md).
