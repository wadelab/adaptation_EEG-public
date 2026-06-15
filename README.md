# Adaptation EEG

Research code for visual adaptation modeling, SSVEP EEG analysis, and a
PsychoPy contrast-matching experiment.

This public repository contains code and experiment definitions only. Raw,
trial-level, participant-level, and recording-level data are intentionally
excluded. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md).

## Setup

Install [`uv`](https://docs.astral.sh/uv/), then create the modeling
environment:

```bash
uv sync
```

Install only the dependency groups needed for a workflow:

```bash
uv sync --group analysis
uv sync --group eeg
```

## Modeling

Run the orientation adaptation reference model:

```bash
uv run python modeling/series_adaptation_model.py --no-plots
```

Run the primary contrast adaptation model:

```bash
uv run python modeling/series_contrast_adaptation_model.py \
  --no-calibrate \
  --no-plots \
  --no-sweep
```

Omit those flags to run the full calibration and diagnostic workflow.

Run the explicit encoder, EEG measurement, and perceptual readout model:

```bash
uv run python modeling/series_contrast_eeg_readout_model.py --no-plots
```

The contrast model can run calibration loops and write generated results under
`calibration_results/`.

## EEG Analysis

Place approved local EEG data under the paths documented in
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), or pass `--data-root` and
`--cache-root` explicitly.

Build the downsampled MNE cache:

```bash
uv run --group eeg python eeg/convert_exp4_ant_to_mne.py --n-jobs 4
```

Run a small pipeline smoke test:

```bash
uv run --group eeg python eeg/exp4_ssvep_pipeline.py \
  --max-files 1 \
  --skip-fif
```

Run the paired pre/post 2F analysis:

```bash
uv run --group eeg python eeg/trial_delta_2f_by_contrast.py
```

Generated EEG products are written under `eeg/outputs*` and ignored by git.

## Psychophysics

Experiment definitions and condition tables are in `psychopy/code/`. PsychoPy
writes participant output to a local `data/` directory; those files must not be
committed without a separate data-sharing review.

Open the `.psyexp` files with the PsychoPy standalone application. For a
Python-managed PsychoPy installation, first install your platform's GUI and
audio build prerequisites, then use:

```bash
uv pip install psychopy
```

Analyze approved local data:

```bash
uv run --group analysis python psychopy/psychophysics_analysis.py \
  --data-dir psychopy/data \
  --no-show
```

## Repository Layout

```text
modeling/       adaptation models and conceptual documentation
eeg/            ANT/MNE conversion, QC, FFT, and SSVEP analysis
psychopy/code/  PsychoPy experiment definitions and condition files
psychopy/       behavioral analysis
```

## Scientific Scope

The models include exploratory and qualitative parameterizations. Defaults and
presets should not be interpreted as fitted quantitative accounts unless a
specific analysis states otherwise.
