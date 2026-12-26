# Reproduction checklist

Choose the evidence level you can actually run.

| Path | Inputs | What a pass establishes |
|---|---|---|
| Unit tests and demo | Code only | I/O, masks, pairing logic, synthetic encode and decode, scene configuration, metrics and table arithmetic |
| Archived table reconstruction | Included numeric CSVs | The recorded errors lead to the printed means and scores |
| Receiver verification | Authorized full state dictionary | Strict load, deterministic synthetic mean, decoder extraction, separate receiver and binary round-trip |
| Input verification | Original frozen binary collection | File identity and hashes of the sampled channel directions |
| Channel receipts | Authorized original float32 codes | Identity of received code bytes before decoding, not reconstruction accuracy |
| End-to-end data evaluation | Frozen inputs and weights | New measurements on the same population. Verify units, code hashes, numerical environment and failures before comparing. |
| Bunny | External renderer, plugin, mesh, light and measured inputs | New paired EXR metrics under the template; asset differences prevent a claim of exact reproduction |
| Training | Frozen grid and a fresh destination | A separate run of the training recipe, not an attempt to recreate the exact binary checkpoint |

## Optional independent checks

```sh
python -m cvt_brdf.check_inputs tables data checked-tables.csv
python -m cvt_brdf.check_inputs codes authorized-codes received.csv
python -m cvt_brdf.receipts received.csv
python -m cvt_brdf.receipts runs/gaussian/records.csv
python -m cvt_brdf.paired bg matched.csv CVT=runs/bg/summary.csv OTHER=other/bg/summary.csv
```

Use one little-endian float32 file named MATERIAL.f32 per material in the authorized code folder. No real code is shipped. The frozen hashes cover all background and Gaussian inputs and the impulsive -30 dB supplement. Other BG levels are verified here via recorded means, not per-seed input receipts. Verification fails on duplicates and omissions. The separate paired command expects compatible measurement summaries created with the same populations, material list, angular domain, units, precision and seeds. Counts alone do not prove that two new runs are comparable. It does not convert an incompatible baseline.

## Scope and numerical checks

The CVT7 checkpoint was privately loaded with strict key matching. Its decoder matched all 39 entries in its historical deployment state dictionary. For one archived code, the portable decoder and archived receiver produced equal CPU tensors. A separate synthetic test compared encoder means and decoder outputs against the original network with no nonzero differences. A local replay from 151 authorized updates reproduced all 3,775 background/Gaussian and 755 impulsive -30 dB received-code digests. That check starts with historical material vectors, not a fresh pass through the measured tables.

Each model has an independent checkpoint. The paper uses only d=7. Inference platform changes can affect output rounding. Strict model identity is not a guarantee of bitwise equivalence across different hardware and software. Deterministic behavior means the formal forward path does not sample the latent variable. The standard data loader deliberately stops on a mismatched input table. No pretrained checkpoint, measured assets, full training run, new measured-data benchmark, baseline inference or fresh rendering is implied by the built-in tests.

## Receiver file audit

The byte inventory in results/receiver_bytes.csv describes the exact original files by SHA-256 and byte length. Each of the four objects counts once. It is not a substitute receiver. The historical deployment folder is optional for archived replay. A compressed distribution, installed Python runtime, training checkpoint, and a receiver shared across 151 updates are different accounting units.

## Noise and figures

Channel assessment is slower than clean reconstruction: one run per channel comprises a background condition and four interference levels, with five seeds per material. The 8,192 locations are for scoring, not encoder input. Results are written to a fresh destination. The raw table retains excluded observations. A failure in the frozen population prevents a successful summary. Inspect the raw records rather than substituting a zero.

The original measured BRDF files and scenes are not bundled. The Gear illustration used the measured chrome-steel material, seed 2026 and -10 dB. Its outputs are not used in the bunny mean. Do not claim to have recreated that figure from the bunny template. No display-space rescaling enters the linear PSNR calculation.
