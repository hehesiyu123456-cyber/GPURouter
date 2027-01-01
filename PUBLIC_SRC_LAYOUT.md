# GPURouter v2.4.2 public Rust source layout

- `LICENSE` — MIT + NO CLAUDE License (MITNC-1.0 / LicenseRef-MITNC-1.0)
- `gpurouter_rs_v3/` — zero-external-crate Rust workspace (`Cargo.toml`, `Cargo.lock`, 6 crates, CUDA kernels + prebuilt sm_61 PTX, offline sidebar UI assets, unit/integration tests)
- `gpurouter_rs_v3_installer/` — Inno Setup script (`GPURouter_v3.iss`), `build_v3_installer.ps1`, wizard assets, `extension-src/` (JLCEDA Pro plugin source)
- `PUBLIC_SRC_LAYOUT.md` — this manifest

Excluded: `target/`, `bench_out/`, `.git/`, `.epro/` `.eprj2/`, `.exe`, `.dll`, `.pyd`, `.mp4`, `.eext`, temporary backups, private absolute paths and credentials.
