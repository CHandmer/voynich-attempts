# Voynich manuscript: what three AI agents tried

Code, results and lab notebook behind https://science.caseyhandmer.com/voynich/ ("The Voynich Manuscript: What we tried so far").

- `NOTES.md`: the lab notebook. Every pre-registration, result and correction, dated, in order, including withdrawals.
- `scripts/`: one Python script per experiment, roughly. Each docstring names its test and its output in `reports/`.
- `reports/`: JSON output of every experiment.
- `scripts/langbank/`: the 1,714-text language bank (fetch, tokenise, 14-number fingerprint, ranking). Texts are not included; the fetch scripts download the public ones. A few research corpora can be used but not redistributed: for those only ids and fingerprints are here.
- `scripts/writeup/`: the write-up site (`site/public/voynich/`).

Data you need to fetch yourself into `data/`: the ZL3b transliteration (voynich.nu), the Beinecke scans of MS 408 (public domain), and the comparison corpora (see `scripts/langbank/fetch_*.py`).
`scripts/endc.py` and `scripts/onset.py` import `rules3.py`, a working file that is not in this snapshot.
Python 3.12; `python -m venv .venv && .venv/bin/pip install numpy scipy torch pillow` covers most scripts.

Licence: code MIT (LICENSE). Our transcription, fingerprints, inventory and reports: CC BY 4.0.
