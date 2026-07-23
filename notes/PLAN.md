# 2-Day Learn-and-Build Plan — Motor Imagery EEG Decoder

**Goal:** Genuinely understand *and* ship a motor-imagery EEG decoder on the BCI
Competition IV-2a dataset (BNCI2014001) — from raw brain signal to a benchmark
table, plus a real-time-style demo. Learn every step well enough to defend it in
an interview.

**Learner profile:** New to *both* signal processing and deep learning, but
comfortable coding. So each concept gets built from the ground up.

**Format:** Jupyter notebooks — narrative markdown + inline plots + small
exercises. We *learn* in notebooks; on Day 2 we also refactor the working code
into a small reusable form so the repo reads like a real project.

**Machine:** All technical work runs on the **Mac Mini M4** (Apple Silicon).
The Intel MacBook is NOT used for training — PyTorch dropped Intel-Mac wheels
after 2.2.2. See `notes/CONTEXT.md` for the full environment story.

**Definition of done (end of Day 2):**
1. Working pipeline on BCI IV-2a.
2. CSP+LDA classical baseline vs. a deep model (EEGNet / ShallowFBCSPNet).
3. Per-subject accuracy table, compared against published numbers.
4. A sliding-window script that simulates online/real-time decoding on held-out data.
5. Written up in the README.

---

## The mental model (read this first — it frames everything)

You imagine moving your **left hand, right hand, both feet, or tongue**. You
don't actually move. Even so, the motor cortex changes its rhythm. Specifically,
the sensorimotor rhythms in the **mu (8–12 Hz)** and **beta (13–30 Hz)** bands
*decrease in power* over the body-part's motor area during imagined movement —
this is called **Event-Related Desynchronization (ERD)**. Left-hand imagery
desynchronizes the *right* hemisphere (motor control is contralateral), and vice
versa. **That spatial + frequency pattern is the entire signal we're decoding.**
Everything in the pipeline exists to expose that pattern to a classifier.

Dataset facts to keep in your head:
- 9 subjects, 2 sessions each (one for train "T", one for eval "E").
- 22 EEG channels (+3 EOG we drop), sampled at 250 Hz.
- 4 classes, 72 trials per class per session → 288 trials/session.
- Each trial: a cue appears, then ~4 s of motor imagery. We epoch around the cue.

---

## DAY 1 — Signal → Understanding → Classical baseline

Aim: by end of day you can load, clean, visualize, and classify EEG with a
*classical* method (CSP + LDA), and you understand **why** each step exists.

### Block 1 (~45 min) — Environment + first raw signal
Notebook: `01_eeg_fundamentals.ipynb`
- Confirm env works (import torch, check `torch.backends.mps.is_available()`).
- Load subject 1 with MOABB, pull one `Raw` object.
- Plot raw traces. Ask: what am I looking at? (channels × time, microvolts.)
- **Concept:** channels are electrode positions on the scalp (10-20 system);
  each is a voltage over time. Learn `ch_names`, `info`, `sfreq`.
- Exercise: find the sampling rate and trial count yourself from the object.

### Block 2 (~60 min) — The frequency domain, ERD, and why filtering matters
Still in `01_eeg_fundamentals.ipynb`
- **Concept:** time domain vs. frequency domain. Plot a Power Spectral Density
  (PSD). See the 1/f shape, line noise, and the mu/beta bumps.
- **Concept:** ERD — compare PSD/power during rest vs. during imagery for a
  left-hand vs right-hand trial over C3/C4. *See the desynchronization with your
  own eyes.* This is the "aha" that makes the rest make sense.
- Exercise: which channel shows the strongest left-vs-right difference?

### Block 3 (~75 min) — Preprocessing pipeline
Notebook: `02_preprocessing.ipynb`
- **Band-pass filter** 8–30 Hz: why we keep only mu+beta and throw away the rest
  (drift, line noise, EMG). What a filter *is* (frequency-selective attenuation).
- Drop EOG channels; pick the 22 EEG channels.
- **Epoching:** cut continuous data into trials aligned to the cue (e.g.,
  0.5–3.5 s post-cue). Now shape is (trials, channels, time).
- Optional: simple artifact rejection. Keep it light for day 1.
- Exercise: change the epoch window and the band; observe the effect later.

### Block 4 (~90 min) — CSP + LDA classical baseline
Notebook: `03_csp_baseline.ipynb`
- **Concept:** Common Spatial Patterns (CSP). Intuition: learn spatial filters
  (weighted channel combinations) that *maximize* the variance difference
  between two classes. Because ERD is a power/variance change, CSP is almost
  purpose-built for this. Visualize CSP patterns as scalp maps — they light up
  over motor cortex. This is the single most important classical idea in BCI.
- **Concept:** LDA classifier on CSP features. Why log-variance features.
- Handle 4 classes (one-vs-rest CSP, or MOABB's approach).
- Proper train/test: train on session "T", test on session "E". No leakage.
- Get a per-subject accuracy number. Expect ~70–85% on good subjects; chance = 25%.
- **This is your baseline. Write the numbers down.**

**End of Day 1 checkpoint:** you can explain ERD, band-pass filtering, epoching,
and CSP, and you have real accuracy numbers from a classical pipeline.

---

## DAY 2 — Deep learning → Benchmark → Real-time demo → Write-up

### Block 5 (~45 min) — PyTorch crash course, EEG-shaped
Notebook: `04_deep_learning.ipynb` (part 1)
- **Concept:** tensors, autograd, a training loop (forward → loss → backward →
  step). Build the *smallest* possible loop on the EEG epochs so the mechanics
  are concrete, not abstract.
- Move data + model to **MPS** (the M4 GPU). Show the speed difference.
- **Concept:** train/validation/test, overfitting, why EEG overfits easily
  (few trials, many parameters).

### Block 6 (~90 min) — EEGNet / ShallowFBCSPNet via Braindecode
Notebook: `04_deep_learning.ipynb` (part 2)
- **Concept:** why a *specialized* CNN beats a generic one. EEGNet's design:
  a temporal conv (learns frequency filters), a depthwise spatial conv (learns
  CSP-like spatial filters — connect this back to Day 1!), separable convs.
  The architecture literally re-learns the pipeline you built by hand.
- Train ShallowFBCSPNet and/or EEGNet with Braindecode on subject 1.
- Watch the loss/accuracy curves. Tune a little (lr, epochs, early stopping).
- Compare to your CSP baseline on the same subject.

### Block 7 (~75 min) — Full benchmark across subjects
Notebook: `05_benchmark.ipynb`
- Loop over all 9 subjects (or a subset if time is tight — be honest about which).
- Use MOABB's evaluation protocol (WithinSession / CrossSession) so results are
  *comparable to published papers* — this is the whole point of MOABB.
- Produce a table: subject × {CSP+LDA, EEGNet} accuracy, plus the mean.
- Compare the mean against published BCI IV-2a numbers (CSP ~68%, EEGNet ~70s,
  ShallowFBCSPNet ~73%). Discuss where you land and why.

### Block 8 (~60 min) — Real-time-style demo
Notebook or script: `06_realtime_demo.py`
- **Concept:** online decoding = sliding a window over a continuous stream and
  classifying each window, instead of using pre-cut trials.
- Take a held-out session, slide a window (e.g., 2 s, 250 ms step), run the
  trained model on each window, plot predicted class vs. true cue timeline.
- This demonstrates you understand the deployment reality, not just offline batch.

### Block 9 (~45 min) — Refactor + write-up
- Pull the reusable functions (load, preprocess, train, evaluate) out of the
  notebooks into a small `src/bci/` module so the repo looks like a real project.
- Update the README: what it does, results table, plots, how to run, what you'd
  do next. This is the portfolio artifact.

**End of Day 2 checkpoint:** trained deep decoder, benchmark table vs. published
work, a real-time demo, and a clean written-up repo.

---

## How we'll actually work together (learning, not just doing)

- I build each notebook with heavy markdown explanation, then **you run it** and
  we discuss what you see.
- At each "Concept" I'll stop and check you can explain it back in your own words
  before moving on. The goal is that you could whiteboard this pipeline cold.
- Every block has a small **exercise** so you touch the code, not just read it.
- If we're behind, we cut *breadth* (fewer subjects, one deep model instead of
  two) but never skip the *understanding* checkpoints.

## Interview-defense checklist (you should be able to answer all of these)
- What is ERD and why does left-hand imagery show up on the right hemisphere?
- Why band-pass 8–30 Hz specifically?
- What does CSP optimize, and why is it suited to motor imagery?
- Why does EEGNet's depthwise spatial conv resemble CSP?
- Why is train-on-T / test-on-E important? What is data leakage here?
- Why is CPU/MPS fine here and you don't need a big GPU?
- What's the difference between offline trial classification and online decoding?
