# AudioSet evaluation selection

`audioset_val_527x10_seed0.csv` is the fixed metadata-only selection used for
AAR evaluation: 5,270 entries, ten from each of the 527 AudioSet classes. Rows
are in the original selection order, before the generator's seed-0 shuffle.
`relative_path` is a class-organized local filename, not a download URL. WAV
basenames identify source YouTube videos; obtain the corresponding annotated
AudioSet segments and retain their segment boundaries.

The selection is adapted from the **AudioSet dataset metadata**, made available
by Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Source: [AudioSet downloads and attribution](https://research.google.com/audioset/download.html).
Adaptation: WNAC's selection of ten evaluation entries per class, with class
names and relative filenames for local audio resolution. This CSV does not
redistribute the AudioSet ontology, YouTube audio or video. The ontology has
separate CC BY-SA 4.0 terms; underlying recordings retain their own rights.

Citation: J. F. Gemmeke et al., *Audio Set: An ontology and human-labeled dataset
for audio events*, ICASSP 2017.

Resolve local paths with `python -m scripts.data.prepare_eval_manifest --help`.
The source-code MIT license does not replace the metadata's CC BY 4.0 terms.
