# CONTEXT — for Claude (read this at the start of every session)

This file is the durable brief so we don't re-derive the setup each session.
The human is learning EEG decoding + deep learning from scratch over 2 days.
Teach as you build. See `notes/PLAN.md` for the day-by-day curriculum.

## The project in one line
Decode imagined movement (left hand / right hand / feet / tongue) from raw EEG
on the BCI Competition IV-2a dataset (MOABB id: `BNCI2014001`), classical
baseline + deep model, benchmarked to published numbers, with a real-time demo.

## Learner profile
- New to BOTH signal processing AND deep learning. Comfortable coding.
- Wants to genuinely LEARN, not just get working code. Stop at each concept and
  check understanding before moving on. Small exercises each block.
- Format: Jupyter notebooks (`notebooks/01_..05_`), refactor to `src/bci/` on Day 2.
- Definition of done: trained decoder + benchmark table vs. published + real-time
  demo + README write-up. ("All of the above.")

## MACHINE SITUATION — important
- **All technical/training work happens on a Mac Mini M4 (Apple Silicon).**
- The Intel MacBook Pro (this repo's original machine) is NOT for training.
  Why: PyTorch stopped shipping Intel-macOS (x86_64) wheels after torch 2.2.2,
  and that ceiling is Python <=3.12; the MacBook has Python 3.14 → `pip install
  torch` fails there. Do not send the human down that path.
- On the M4: native arm64 wheels exist, and **PyTorch MPS (Metal) GPU
  acceleration works** — use `device = "mps" if torch.backends.mps.is_available()
  else "cpu"`. This dataset is small (288 trials/session, 22 ch, 250 Hz) so even
  CPU is fine, but MPS is a nice speed win and a good teaching moment.

## Environment (set up fresh on the M4)
Recommended: **Python 3.12** (satisfies all libs: braindecode needs >=3.11,
numpy 2.5 needs >=3.12, torch has full 3.12 arm64 wheels).

```bash
# on the M4, with python 3.12 available (e.g. via homebrew: brew install python@3.12)
cd ~/Repos/BCI            # after cloning/syncing the repo to the M4
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch mne moabb braindecode scikit-learn jupyter matplotlib
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```
Latest verified versions (2026-07): torch 2.13, mne 1.12.1, moabb 1.5.0,
braindecode 1.6.1, scikit-learn 1.9.0, numpy 2.5.1. Pin only if something breaks.

## Existing code
- `main.py` — starter script: sets `MNE_DATA` to a local `./data/` folder, loads
  BNCI2014001 subject 1 via MOABB, prints sessions/channels, plots raw. Good
  seed for notebook 01. Note MOABB's `get_data()` returns a nested dict:
  `data[subject][session][run] -> Raw` (structure can vary by moabb version —
  verify shape at runtime, main.py already does the "grab first key" dance).
- `.gitignore` already excludes `data/`, venvs, `*.mat/*.gdf/*.fif` (dataset
  files are big — first run downloads them into `./data/`, may take a while).

## Dataset facts (BCI IV-2a / BNCI2014001)
- 9 subjects, 2 sessions each: "T"(train) + "E"(eval). 22 EEG + 3 EOG ch @ 250 Hz.
- 4 classes: left hand, right hand, feet, tongue. 72 trials/class/session = 288.
- Signal of interest: ERD in mu (8-12 Hz) + beta (13-30 Hz) over motor cortex,
  contralateral to imagined limb. Standard band-pass: 8-30 Hz. Epoch ~0.5-3.5s
  post-cue. Proper eval: train on "T", test on "E" (no leakage).
- Published rough targets to compare against: CSP+LDA ~68%, EEGNet ~70s%,
  ShallowFBCSPNet ~73% mean over 9 subjects. Chance = 25%.

## Teaching guardrails
- At every "Concept" checkpoint, have them explain it back before proceeding.
- If behind schedule, cut breadth (fewer subjects / one deep model), never cut
  the understanding checkpoints.
- The recurring "aha": EEGNet's temporal conv ~= band-pass filter learning, and
  its depthwise spatial conv ~= CSP. The deep net re-learns the hand-built
  pipeline. Keep pointing back to this.

## Progress log (update as we go)
- 2026-07-21/23: Repo scoped. Env constraints diagnosed (Intel MacBook can't run
  torch; moving to M4). PLAN.md + CONTEXT.md written. Notebooks not yet built.
- NEXT: on the M4, set up the 3.12 venv, then build `01_eeg_fundamentals.ipynb`.
