# Archived table inputs

Run `python -m cvt_brdf.tables` in the repository root. The calculations check key coverage before reporting means and relative scores. Run `python -m cvt_brdf.replay` for a separate CVT7-only extract. These paths do not call the networks.

- `quality.csv`: per-material BRDF errors for five settings and seven paired bunny measurements for all seven settings. Rows with blank image columns are BRDF measurements; image rows are separate. No GT images or private paths are included.
- `archived_means.csv`: the accepted full-domain Additive and Fre figures survive here as version-specific aggregates. The earlier Additive evaluation covered only 100 materials; it is not used. Historical per-material records for the earlier Fre export are not substituted either.
- `storage.csv`: decimal byte counts from the frozen deployments. The update is not a packet trace. The SN payload includes one vector for each color channel. The setting suffix is not a universal byte count.
- `channel.csv`: CVT, SN and Additive. Gaussian rows retain paired keys. BG background and -30 dB retain matched seed keys. The -20, -10 and 0 dB BG extracts are precomputed per-material seed means on that same population, not synthetic seed rows. They support reconstruction of the material-level table, not independent recovery of every sample.
- `cvt7.csv`: a compact projection of the CVT evidence. It is a cross-check, not extra observations.

The second table includes the two separate background means. Derive the eight-condition mean without background. For the pooled competitor mean, average the sixteen competitor cells. Calculate scores from unrounded values. No per-material winner selection is performed. Numbers from third-party methods are archived measurements of local settings; this repository does not execute or license their implementations.

- `receiver_bytes.csv`: identity and uncompressed size of each of the four original shared receiver files. Source text and state dictionaries themselves are excluded.
- `received_sha256.csv`: archived CVT7 code digests, not decoded samples or predictions. The BG supplement here verifies only -30 dB. Other levels are available in the metric extracts.
