# Input preparation and external assets

Place the 100 MERL files in `data/brdfs` and the 51 converted RGL files in `data/RGL`. For each manifest row the path is `data/<source>/<material>.binary`. SHA-256 applies to the entire file. Never replace a file merely because the name matches.

* [MERL BRDF database](https://www.merl.com/research/downloads/BRDF/): see the [versioned distribution](https://zenodo.org/records/8101681). Check parameterization, license and digest before use.
* [EPFL RGL](https://rgl.epfl.ch/materials/): see the [database description](https://rgl.epfl.ch/pages/lab/material-database). Obtain permission for the exact preprocessed tables. A native adaptive file must be evaluated on the historical grid using the correct original converter; this archive does not establish that conversion from the official downloads. A file extension change or approximate resampling is not a reproduction.

The input consists of three little-endian int32 dimensions (90, 90, 180), followed by three C-order planes of float64. The loader checks dimensions, length and finiteness, casts to float32 and transposes the spatial axes. Do not apply a second RGB scale or replace the invalid sentinel before encoding. The loader and writer in `codec.py` are inverse layout operations for finite nonnegative float32 predictions. Binary carrier files are not the measured tensor's nominal single-precision size.

The manifest validator checks both membership and content. For a quick check before a long run:

```sh
python -c "from cvt_brdf.data import materials; print(sum(1 for _ in materials('data')))"
```

Expected count: 151. Training keeps the tables in memory. Quality and channel evaluation iterate them in two passes. The default quality command writes only records; exporting all reconstructed tables requires about 5.3 GB of extra disk. Use a fresh, separate destination.

For the historical rendering route use a licensed [Mitsuba](https://www.mitsuba-renderer.org/) 0.6-compatible build with the merl plugin, the corresponding reduced [Stanford bunny](https://graphics.stanford.edu/data/3Dscanrep/) OBJ and the original [light probe](https://www.pauldebevec.com/Probes/) in latitude-longitude EXR format. These links identify the asset families; an arbitrary mesh decimation or map conversion is not the historical asset. Supply mesh and light as separate arguments. Exact asset distribution and renderer build availability are not guaranteed. A generated template with placeholders alone is not validation of a rendered result.
