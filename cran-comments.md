## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new submission.

## Test environments

* Local Ubuntu 24.04 LTS (x86_64-pc-linux-gnu), R 4.3.3 (`CARGO_NET_OFFLINE=true`)
* GitHub Actions: `ubuntu-latest` (R release), `macos-latest` (arm64, R release), `windows-latest` (x86_64 UCRT, R release)

## Notes for CRAN maintainers

* Rust crates.io dependencies (`savvy`, `libm`, etc.) are vendored into `src/rust/vendor.tar.xz` and unpacked portably offline during installation via R's internal `utils::untar(..., tar = "internal")`; `src/rust/xmanifold-core` contains the first-party `#![no_std]` core crate. No network access occurs at install or check time.
* All vendored Rust crate authors and licenses are listed in `inst/AUTHORS` and credited in `Authors@R`.
* Optional `Enhances` packages (`lkj`, `xgrad`, `xsolver`) are companion packages in our current CRAN submission wave (`https://github.com/alrobles/lkj`, `https://github.com/alrobles/xgrad`, `https://github.com/alrobles/xsolver`); all references are strictly optional and guarded with `requireNamespace(..., quietly = TRUE)` and `testthat::skip_if_not_installed()`.
