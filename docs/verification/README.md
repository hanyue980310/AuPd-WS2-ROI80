# ROI80 local validation

2 December 2026, candidate 0.2.0. Complete 6,400-frame inference uses the unchanged original experimental checkpoint and recorded TensorFlow CPU dependencies. The 332×332 local canvas has a 314×314 context-complete comparison region, which is bitwise equal to the corresponding archived parent region. Maximum absolute difference and RMSE are 0. The archived 200 × 200 evaluation ROI yields SSIM 0.7574971255720346 and Pearson 0.7829627419660204, with no registration refitting.

The test suite ran 37 tests: 36 passed and one real-AuPd-training-data check was skipped because the training record is an optional download. The frozen checkpoint, actual ROI input, source mapping, coordinate and partial-scan guards, exact interior assembly and fixed evaluation were exercised. Data export checked all 6,400 diffraction arrays and source coordinates after writing. See the JSON reports in this directory.

The `full_extension_` reports are retained validation evidence from the unchanged full-scan candidate. They are not baselines rerun from cropped input. The pinned inference dependencies passed a fresh installation and ROI80 replay. Full three-epoch retraining was not performed. Local timings in runtime metadata describe validation only, not new paper performance results. See the current [release and licence notes](../../LICENSE_STATUS.md).
