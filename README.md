# Motor Imagery EEG Decoder

Decoding motor imagery from EEG signals. You imagine moving your left hand, right hand, feet, or tongue, and the model figures out which one from the raw brain activity.

## What it does

Takes raw EEG recordings, cleans them up, and classifies which movement the person was imagining. Built on public benchmark datasets so results are reproducible and comparable to published work.

## Stack


MNE-Python — EEG loading, filtering, epoching
Braindecode — deep learning models for EEG
MOABB — standardized benchmark datasets and evaluation


## Pipeline


Load raw EEG from public motor imagery datasets
Preprocess (filter, artifact handling, epoch around cues)
Train decoder on imagined-movement classes
Evaluate against standard MOABB benchmarks


## Status

Work in progress. Portfolio artifact for a pivot into neural signal decoding.

## Setup

### Recommended: Create a clean virtual environment
python -m venv eeg-decoder-env
source eeg-decoder-env/bin/activate

### Install core libraries
pip install mne braindecode moabb torch torchvision

## License

MIT