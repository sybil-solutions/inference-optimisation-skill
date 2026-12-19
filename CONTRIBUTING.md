# Contributing

Thanks for helping improve `inference-optimisation`. Keeping pull requests scoped by type avoids merge conflicts and keeps the skill tight.

## Where each contribution belongs

- **Harness/script fixes and new tools (`skills/inference-optimisation/scripts/`):** open a PR in this repo.
  - Keep Python scripts standard-library only (optional lazy imports only for device probes).
  - Keep shell scripts compatible with bash 3.2+ and POSIX `awk` so they run on macOS and Linux.
  - Include `unittest` coverage under `tests/` and verify `python3 -m unittest discover -s tests -v`.
- **General levers, methodology, and hardware gotchas (`skills/inference-optimisation/references/`):** open a PR in this repo.
  - Keep entries concise, version-pinned, and backed by measured numbers (hardware, model, quant, engine version, before -> after, and how it was measured).
  - Negative results and measurement traps are especially welcome.
- **Model/hardware benchmark recipes and result tables:** submit them to [sybil-solutions/local-ai-registry](https://github.com/sybil-solutions/local-ai-registry) rather than appending result tables directly to `README.md`.

## Before opening a PR

1. Branch off the latest `main` and keep one logical change per PR.
2. Run the local checks:
   - `python3 -m unittest discover -s tests -v` (if `tests/` is present)
   - `bash -n skills/inference-optimisation/scripts/*.sh`
3. Check `git diff` for secrets, credential paths, tokens, personal emails, and home-directory usernames.
4. State clearly what you verified and what you did *not* verify.

## License

Contributions are submitted under the repository's MIT License.
