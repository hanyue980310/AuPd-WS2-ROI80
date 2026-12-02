# Provenance and attribution

The experimental acquisitions and ePIE reconstructions were supplied by Prof. Chen and the collaborating experimental team. Han's project code and trained model implement the supervised local inference and assembly. Final release credits and licences remain for team confirmation.

Original AuPd archive:
`AuPd_CL=165_C2=70_400x400_stp0p5A_t220us_DFn30_HS_fullCCD_fulldata_ProbeCenter.mat`

Original WS₂ hole archive:
`Copy of PHYS_CL=165_C2=70_300x300_stp0p5A_t0p001s_DF0-5_fulldata_ProbeCenter.mat`

These are stored binned 63 × 63 arrays. The release does not provide unbinned 512 × 512 detector frames. WS₂ ROI80 uses exact parent scan IDs, unchanged float64 diffraction and stored coordinates. The AuPd optional training indices remain recipe-reconstructed, not recovered historical index files.

The frozen checkpoint SHA-256 is `9150a6425ea1a9a80ba3d007ca02ef4bb83d8653d14df2ca2b07ce901e8ac63f`. It is the archived experimental checkpoint, not the buffer20 assessment or synthetic model. No reference phase or complex probe is supplied during neural inference.

Full-field expected arrays are archived comparisons generated from the full acquisition; the ROI command does not claim to regenerate those entire fields. Refer to data/provenance.json for source, parent and exported file hashes.
