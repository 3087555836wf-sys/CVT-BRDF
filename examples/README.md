# Minimal synthetic example

Run `python -m cvt_brdf.demo` from a working installation. It creates a temporary input table, runs a clean transfer and both noise modes, and prints errors for the seven-dimensional paper model. No checkpoint or measured table is required. No example output is a quality benchmark.

For a measured BRDF, use the encode and decode commands in the [main guide](../README.md). The input filename is a manifest entry. Supply the actual data only in an external working folder, not in this tree.
