# D2 Protocol Evidence Small Package

This package contains small evidence files needed to support the D3/final manuscript package.

Included:

- D2 protocol audit JSON files.
- D2 target split CSVs and split audit files.
- D2 scripts, Markdown files, JSON/YAML config or stage summaries relevant to NCBT, IDSP-AE, reconstruction, audits, and splits.
- Final evidence files added after the manuscript evidence-gap review.
- Five sample NCBT+IDSP-AE reconstructed images per KL class under `D2/recon/source_B_ncbt_idspae_recon_images/`.

Excluded:

- Model weights and checkpoints: `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`.
- Full reconstructed image folders beyond the 25 selected sample images.
- Large training directories and heavy GPU outputs.

Important interpretation boundary:

- The target split is deduplicated and stratified at image level.
- Current `patient_id` values are image-level fallbacks, not authoritative patient identifiers.
- Bootstrap CIs in `final/artifacts/*_image_bootstrap_ci.json` are image-level CIs, not patient-level CIs.
