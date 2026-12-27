# Arithmetic Resonances and Congruence Memory in Structured p-Adic Matrix Groups

**Author:** Aleksandr Kiselov (Independent researcher, Ukraine)  
**Manuscript date:** 2026-12-27  
**Package:** manuscript accompaniment (XI-G–XI-M), draft v1.0

This archive is a reproducibility companion, not a journal acceptance or an externally deposited release. The manuscript is supplied separately as a PDF; its editable LaTeX source is also in this archive.

## Reproduce

Tested with Python 3.12.16 and NumPy 2.3.5. No internet access, GPU, commercial solver, or additional data is required after installing NumPy. The published test cases use exact integer arithmetic with explicit bounds or Python integers as appropriate.

From this directory:

```sh
python -m pip install -r requirements.txt
python verify_all.py
```

The runner executes each module on a temporary copy, checks its exit status and PASS flag, and compares the regenerated JSON with the reference JSON **as data**, not just the headline status. It saves regenerated data and stdout/stderr logs under `rerun_results/`; it does not change the reference outputs. The default stage sequence GHIJKLMX includes the supplemental check X. A subset can be reproduced as follows:

```sh
python verify_all.py --stages LM
python verify_all.py --stages X
```

For a standalone two-stage check of the main canonical-family results, without the folder structure:

```sh
python verify_XI_LM.py
```

The latter writes a combined `XI_LM_results.json`. It is not a replacement for the complete G–M suite when reviewing the measurement and counter results.

## Files and claim mapping

| Program | Manuscript content | Reference output |
|---|---|---|
| code/verify_XI_G.py | Ternary third-order signatures and sharpness witness | results/XI_G_results.json |
| code/verify_XI_H.py | Fourth-order shuffle, row kernels and witnesses | results/XI_H_results.json |
| code/verify_XI_I.py | Exact sensing ranks, probe designs and decoder | results/XI_I_results.json |
| code/verify_XI_J.py | Autonomous counter packing, merge and small group checks | results/XI_J_results.json |
| code/verify_XI_K.py | Canonical fourth-order certificates and counter signatures | results/XI_K_results.json |
| code/verify_XI_L.py | Canonical word-depth and resonance checks | results/XI_L_results.json |
| code/verify_XI_M.py | Fifth- and sixth-order rank/Smith certificates | results/XI_M_results.json |
| code/verify_article_extra.py | Direct p=5, s=1 log-lattice check at h=8 | results/article_extra_results.json |

The stage labels are historical internal labels; they are not equation or theorem numbers in the integrated manuscript. The extra verifier imports functions of XI-M. The seven stage verifiers otherwise reconstruct their own inputs from formulas.

The two-digit finite certificates at specific primes are used with the analytic transfer in the paper. Random or bounded word tests do not prove the general all-length theorem. The sixth-order law at p=7 applies up to h=6s+6, not every precision. The standalone verifier performs the same L and M checks in separate local function scopes.

## Reading and editing the manuscript

The `.tex` source uses standard TeX Live packages: amsart, amsmath, amssymb, amsthm, geometry, booktabs, array and hyperref. Run pdflatex twice (or latexmk) for resolved references. The PDF was rendered and inspected at all 15 pages; the source is provided to make revision and journal formatting possible.

## Integrity and citation

`SHA256SUMS` records the archive contents (excluding the manifest itself). On a Unix-like system: `sha256sum -c SHA256SUMS`.

See `CITATION.cff` for provisional citation metadata. There is no DOI or repository URL for this package yet; update the citation after an authorized deposition. No license is assigned by this draft package. The author should choose the manuscript and software licenses, confirm author metadata and approve the final release before public deposition. Do not interpret a missing license as permission for unrestricted redistribution.
