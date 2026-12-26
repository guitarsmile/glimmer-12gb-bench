# Project Instructions — `glimmer-12gb-bench` (`Contract v1.1`)

This file keeps the benchmark **100% tool- and agent-agnostic** so any engineer or clean session can audit, reproduce, or extend the study without relying on conversational memory.

## Mandatory Reading Before Acting
1. [README.md](README.md) — overview, target matrix, local configuration (`.env.local.example`), and reproduction commands.
2. [docs/01-theoretical-foundations.md](docs/01-theoretical-foundations.md) — first-order memory-bandwidth sensitivity model, speculative batch verification (`DFlash-2`), and binary-verified GGUF KV cache equations (`39` SWA-`2048` + `13` Global layers, `2` KV heads, `d_h = 128`).
3. [docs/02-methodology-and-contract.md](docs/02-methodology-and-contract.md) — Experimental Contract `v1.1`, hermetic `bwrap --unshare-all` sandbox, `5×5` position-balanced Latin square, fail-closed isolation gates, and *Threats to Validity*.
4. [docs/03-engineering-lab-notes.md](docs/03-engineering-lab-notes.md) — calibration notes and forensic lessons from `v1.0` to `v1.1`.
5. [docs/04-official-results.md](docs/04-official-results.md) — reconciled baseline observations (`v1.0`) and `Contract v1.1` execution status.

## Inviolable Rules
- **Host Isolation & Zero-Swap Pre-Flight Gates:** Configure host-specific mount paths, optional VM isolation (`GLIMMER_ISOLATION_VM_NAME`), and external daemon checks (`GLIMMER_EXTERNAL_OLLAMA_PS_URL`) in untracked `.env.local` (copied from `.env.local.example`). Never launch GPU campaigns (`C0`–`C4`) while a configured isolation VM is running, while external inference daemons hold VRAM, while `SwapUsed > 0.05 GiB`, or while initial GPU temperature exceeds `55 °C`.
- **Public Privacy Hygiene:** Never hardcode personal home paths, partition UUIDs, corporate VM names, or private RFC1918/CGNAT service endpoints in tracked files. `bench/provenance.py` sanitizes CLI arguments and preflight attestations before writing `results/*.json`.
- **Provenance Integrity (`TRACKED_GLOBS`):** Do not edit files matching `Makefile`, `bench/*.py`, `fixtures/*.{py,json}`, `fixtures/agentic/**/*.py`, or `tests/*.py` after collecting an official `Contract v1.1` dataset without bumping the contract version.
- **Post-Processing Outside `TRACKED_GLOBS`:** `scripts/fetch_models.py`, `scripts/audit_artifacts.py`, `scripts/verify_article_claims.py`, and `scripts/generate_editorial_svgs.py` live in `scripts/` so auditing and SVG regeneration never invalidate `code_sha256`.
- **Mandatory Objective Verification Before Publishing Tables or Figures:**
  ```bash
  make test
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/audit_artifacts.py --results-dir results --require-full-pack --fail-on-warn
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/verify_article_claims.py --results-dir results --article-pt /path/to/pt.md --article-en /path/to/en.md --assets-dir editorial_assets
  ```
- **Git & Authorship:** Never run `git commit` or `git push` without explicit approval from the author; commits never carry agent authorship trailers (`Co-Authored-By`, `Generated with…`).
