# Protocol and interpretation

## Model and quality domain

Use the full model, seven-dimensional mean code, no encoder pooling across rows and seven decoder registers. The raw forward path includes stochastic training-time sampling. Inference calls the encoder and decoder separately. The model works in the dataset's stored units. The logarithm inside the network is not the RMS-LogE metric. Do not apply display scaling to the network inputs.

Use the same 100 MERL and 51 RGL materials in training and evaluation. No unseen test split is implied. No new weights are required for archived replay. The code handles only finite, measured tables with the frozen identities for population runs. Training shuffles the MERL collection followed by RGL as a single dataset. The mask comes from entries of the first training table that are not -1. For full quality, include only directions for which the three reference channels are valid. Each predicted value must be finite and nonnegative in the evaluated region. Define error on matching reference and reconstructed entries as follows:

- RMS-LogE: square root of the mean squared difference between natural logarithms after adding 0.001 to each argument.
- MAE: mean absolute difference. MSE: mean squared difference. RMSE: square root of that material's MSE.
- Report arithmetic means of the per-material metrics. In particular, mean RMSE is not the square root of mean MSE. Divide MSE by 100,000,000 only for table display.

## Paired channels

The simulation modifies the transmitted material vector, not a measured direction or network weight. The internal JSR field denotes the same interference-to-signal power ratio as in the paper. A negative value represents interference weaker than the mean signal.

1. Encode each material once with deterministic inference. Estimate per-coordinate center and population standard deviation on the frozen 20 names in the calibration file. Floor each scale at 1e-6. Divide standardized codes by the common RMS factor per complex use, then apply the frozen method gain. The calibration subset is not a held-out test. Do not renormalize individual materials.
2. Pair adjacent entries as real and imaginary parts. For seven real numbers, append one zero, forming four complex symbols. Apply interference after the affine map and padding. The ordinary 28-byte payload does not include the simulation constants. Normalize the mean symbol energy over the collection, not each packet.
3. For each seed, draw independent real and imaginary Gaussian components of variance 1/2. Add complex background noise scaled by sqrt(0.001), corresponding to 30 dB background SNR. With interference ratio r = 10^(JSR/10), add a second independent complex normal scaled by sqrt(r). For impulsive interference multiply the second stream by an independent per-symbol Bernoulli(0.2) indicator and use sqrt(r/0.2) instead. Real and imaginary components of the same symbol share a switch. Keep zero-hit packets. Expected interference energy is matched, not realized packet power. No clipping, retries or bit flips.
4. Remove padding and reverse the scaling before passing float32 material codes to the decoder. The source code retains the historical stream identifiers and Philox seeding. Do not rewrite them based on a renamed table heading.
5. Use 8,192 distinct, sorted, uniformly sampled valid grid positions per material. Freeze across conditions and seeds. Evaluate over those directions and all channels. This is not the full-domain clean table. Record all outcomes before restricting to the common population.
6. Use 151 x 5 = 755 pairs per Gaussian condition. BG excludes the ten original incomplete keys at 0 dB for all levels and its background. This mask is not recomputed for CVT alone. Average seeds within each material, then average materials equally. Do not silently drop additional failures. Relative increase is 100 times (error minus matched background) divided by that background. Relative score is 100 times the minimum method mean divided by the method mean within each level, not a win probability.

## Rendering and byte accounting

See the frozen scene in the package. Marked invalid GT triplets are set to zero only when producing the reference table for the renderer. This operation is not a prediction repair. Use the same reference for all methods, retain every pixel including the background and average image scores across the seven materials. PSNR uses 10 log10(max(GT)^2 / RGB MSE) on linear RGB. The color conversion in render.py fixes 179 cd/m2 per renderer unit, applies the BT.2100 primary and LMS matrices, PQ, and half weighting of the T component. Mean pixel distance is multiplied by 720. The scale is assumed, not measured.

Use decimal MB for the receiver. The historical package includes 28,424 B (config.json), 2,597,819 B (decoder_state.pt), 7,762 B (network_source.py), 6,732 B (receiver.py). These bytes exclude the shared runtime. See the accounting script for the historical file format. Receiver extraction creates a usable new file and does not recreate historical packaging overhead. Encoding a measured table does not measure application transfer latency.

## Commands and saved records

For d=7 the codec supports both the full decoder and a decoder-only process. The sender must supply a processed grid in the recorded layout. Installed paths read manifests via package-relative filenames. The frozen channel gains are defined in channel.py. Model calibration and simulation parameters are distinct from the receiver in the error-free storage measurement.

Each evaluation writes the checkpoint and input manifest identities. Both channel kinds produce five conditions per material-seed pair, including the background condition. Values above the maximum representable decoded float are not repaired. A new row marked INVALID_OUTPUT is not evidence of a poor finite image and is not included as zero error. The code stops on a missing input identity. Keep directories from different checkpoints and protocols separate.

New CVT7 summaries and numbers from other implementations may be compared with the paired command described in REPRODUCIBILITY.md only after independent key verification. The archived tables use exactly the methods evaluated in the manuscript.
