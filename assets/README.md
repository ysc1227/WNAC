# README artwork

- `figures/wnac-overview.svg` presents Figure 2 from the WNAC paper. The original
  raster figure is embedded byte-for-byte inside a white SVG frame so its
  transparent background remains readable on both light and dark pages.
- `badges/` contains local, rounded link badges with original vector icons.
  They do not depend on a badge service, analytics endpoint or external font.

To regenerate the assets from the original architecture PNG:

```bash
python -m scripts.release.prepare_readme_assets --figure /path/to/figure_2_AAR.png
```

These assets contain no listening-test records or evaluation results.
