# Data Availability

This repository contains analysis code and PsychoPy experiment definitions,
but it does not contain human-participant data.

Excluded material includes:

- raw and trial-level PsychoPy output
- raw ANT EEG recordings and trigger files
- cached MNE recordings and per-recording intermediate products
- participant-level and recording-level derived tables

These files are excluded to avoid publishing identifiable or
potentially re-identifiable research data without an explicit data-sharing
review.

## Expected Local Layout

The EEG scripts use these portable defaults:

```text
data/eeg/raw/          raw .cnt/.trg recordings
data/eeg/cache_200hz/  cached MNE FIF and interval files
```

You can override them with command-line arguments or environment variables:

```bash
export ADAPTATION_EEG_RAW_DATA_ROOT=/path/to/raw/eeg
export ADAPTATION_EEG_CACHE_ROOT=/path/to/cached/eeg
```

The psychophysics analysis reads `psychopy/data/` by default. Override it with:

```bash
uv run --group analysis python psychopy/psychophysics_analysis.py \
  --data-dir /path/to/approved/psychophysics/data
```

