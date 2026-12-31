# Small stellar templates (RSP)

| File | Original name | MD5 |
|---|---|---|
| `rsp-4.fits` | `desi-d57ts-obs-cl-4.fits` | `81833a77e01ae592e3ea4dbf363a2e59` |
| `rsp-36.fits` | `desi-d57ts-obs-cl-36.fits` | `71b65084dddc38d3cbc71801822ddc87` |

Empirical templates of 4 and 36 groups of DESI stars, version 57: <https://doi.org/10.5281/zenodo.25768488>. They are included for the
examples and the notebooks. For science, use the library of 342 templates of the same record.

The survey run of LVM-DAP 2.1.6 used version 48 (<https://doi.org/10.5281/zenodo.24582771>). Version 57 is now the recommended one. Until
2026-12-30 these files were model templates of version 41, which should not be used for science.

The extension `PDF_LOGG_MET` contains log g and [alpha/M], although its `X` and `Y` keywords say MET and LOGG.
