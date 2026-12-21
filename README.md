# InkMorph Restoration Synthetic Dataset Generator — v2 Patch

This patch fixes pilot sampling bias and expands synthetic notebook-rule variation.
It does not change IAM source files or the existing split CSVs.

## What changed

- Writer-balanced round-robin sampling replaces CSV-first-row selection.
- With `--limit-per-split 48`, the first 48 training samples come from 48 different writers (provided at least 48 writers have usable rows).
- For larger limits, writers contribute in successive rounds, keeping sample counts as even as possible.
- Validation 1 and validation 2 are sampled independently within their existing writer-independent split files.
- The IAM `test.csv` is still excluded and is never read by the generator.
- Synthetic notebook rules now cover faint, medium and strong intensity profiles, with broader thickness and spacing variation.
- Rule strength and thickness are recorded in the manifest.
- A writer-distribution summary is included in `config.json` and printed at the end.

## Install

Extract the ZIP and merge its `preprocessing`, `scripts`, and `tests` folders into the project root:

`D:\PROJECTS\InkMorph\`

Replace the existing `preprocessing\synthetic_pairs.py` and `scripts\build_restoration_dataset.py` when prompted. Add `preprocessing\sampling.py`.
Do not replace `data`, `.venv`, model checkpoints, or the IAM dataset.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_synthetic_pairs.py" -v
```

## Generate a fresh pilot

The v1 output is preserved. The default v2 output is a separate folder:

```powershell
.\.venv\Scripts\python.exe scripts\build_restoration_dataset.py --limit-per-split 48 --variants-per-line 1
```

Expected writer coverage (assuming the known split writer counts):

- train: 48 distinct writers out of the 283 in the train split;
- validation1: all 46 writers represented in 48 samples;
- validation2: all 43 writers represented in 48 samples.

For the full dataset, use `--limit-per-split 0`; the sampler interleaves every usable row across writers. Consider `--variants-per-line 2` only after inspecting the v2 pilot.

## Output safety

By default the script writes to `data\restoration_synthetic_v2`. It refuses to overwrite an existing manifest unless `--overwrite` is explicitly supplied. `--overwrite` deletes only the selected synthetic output directory.
