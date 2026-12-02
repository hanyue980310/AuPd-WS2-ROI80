# Data tiers

Core: `ws2_hole_roi80.h5`, exactly 80 × 80 WS₂ scan positions, 6,400 patterns. The fixed parent bounds and lossless source mapping are in provenance.json and ../docs/roi80.md.

Optional training: extract the separate AuPd training archive into the same parent directory to add `data/aupd_training.h5` and the AuPd reference. Frozen inference does not read them.

Optional full scan: use the retained full-scan extension for original 300 × 300 analytical benchmarks. Core references and expected phase maps remain full field for context.
