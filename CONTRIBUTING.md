# Contributing to EyeText AI

1. Fork and branch (`feat/<name>`, `fix/<name>`, `docs/<name>`, `chore/<name>`).
2. Follow [Conventional Commits](https://www.conventionalcommits.org/).
3. Run tests and dashboard validation before opening a PR:
   ```bash
   python -m unittest discover -s tests -v
   python -m src.synthetic_ocr_check
   node --test web/tests/*.test.mjs
   python3 scripts/update_readme.py
   python3 scripts/update_readme.py --validate-only
   ```
4. Never fabricate OCR accuracy numbers — keep synthetic and real-world evaluations clearly distinguished.
