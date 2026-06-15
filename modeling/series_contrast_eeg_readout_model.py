# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib",
#     "numpy",
# ]
# ///

"""Explicit linking model for contrast appearance and EEG SSVEP amplitude.

This script implements the structure sketched in EEG_PSYCHOPHYSICS_LINKING_NOTE.md:

1. Latent V1 encoder
   - population of sigmoidal Naka-Rushton contrast transducers
   - log-normal c50 distribution concentrated near low contrast (~0.1)
   - adaptation via gain reduction, optional retuning, and redistribution toward
     less-adapted channels

2. EEG measurement layer
   - latent phase-locked signal derived from pooled slope mass
   - phase-locking/coherence can improve when encoder noise is reduced
   - measured FFT amplitude is phase-locked signal plus broadband baseline
   - tiny phase-locked signals are compressed by a measurement floor

3. Perceptual readout
   - labeled-line/codebook decoder
   - each channel carries a contrast label tied to its c50
   - decoder matches the observed population response against an assumed
     codebook in log-response space
   - decoder-awareness interpolates between pre- and post-adaptation codebooks
   - final reported appearance is a compressed expression of the raw decoder
     mismatch, allowing modest low-contrast boosts without explosive ratios

The purpose is to build linked estimates of:
- psychophysical appearance,
- raw EEG SSVEP amplitude,
- and EEG SNR

from the same latent adaptation state.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def integrate_trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


@dataclass
class Config:
    seed: int = 1
    n_neurons: int = 4000
    exponent: float = 2.4
    c50_mu: float = 0.10
    c50_sigma_ln: float = 0.45
    min_c50: float = 1e-4
    rmax: float = 1.0
    neural_baseline: float = 0.01
    adaptor: float = 0.80
    apply_retune: bool = True
    retune_strength: float = 0.35
    retune_log_bandwidth: float = 1.50
    gain_depth: float = 0.15
    gain_exponent: float = 1.10
    redistribution_strength: float = 0.00
    use_spatial_normalization: bool = False
    normalization_constant: float = 0.20
    normalization_center_weight: float = 0.25
    normalization_surround_weight: float = 1.00
    normalization_surround_probe_fraction: float = 1.00
    suppressive_c50_scale: float = 0.50
    suppressive_gain_depth: float = 0.55
    suppressive_gain_exponent: float = 1.10
    encoder_noise_scale_pre: float = 1.00
    encoder_noise_scale_post: float = 0.90
    decoder_awareness: float = 0.00
    decoder_suppressive_awareness: float = -1.00
    decoder_evidence_weight: float = 2.00
    decoder_label_weight: float = 0.20
    decoder_temperature: float = 0.08
    appearance_positive_gain: float = 0.10
    appearance_negative_gain: float = 0.40
    appearance_evidence_boost_gain: float = 0.00
    appearance_evidence_boost_decay: float = 0.20
    eeg_signal_scale: float = 1.00
    eeg_coherence_gain: float = 2.20
    eeg_baseline_offset: float = 0.06
    eeg_baseline_slope: float = 0.05
    eeg_post_baseline_scale: float = 0.82
    eeg_measurement_floor: float = 0.004
    contrast_grid_points: int = 160
    decoder_grid_points: int = 300
    plot: bool = True
    save_figure: str = ""
    save_json: str = ""
    summary_contrasts: tuple[float, ...] = (0.05, 0.10, 0.20, 0.40, 0.60, 0.80)


PRESET_OVERRIDES: dict[str, dict[str, float | bool]] = {
    "default": {},
    "lum-linear-crossover": {
        "use_spatial_normalization": True,
        "normalization_constant": 0.09962538183495807,
        "normalization_center_weight": 0.23333965830515568,
        "normalization_surround_weight": 1.6732727752578969,
        "normalization_surround_probe_fraction": 0.8002584094174133,
        "suppressive_c50_scale": 0.0705629758316071,
        "suppressive_gain_depth": 0.7010197817539844,
        "suppressive_gain_exponent": 0.8590182993263906,
        "gain_depth": 0.11289041944238344,
        "gain_exponent": 1.1096961912260952,
        "retune_strength": 0.03823143038630665,
        "retune_log_bandwidth": 1.0433406873442916,
        "decoder_awareness": 0.1840566808290072,
        "decoder_suppressive_awareness": 0.9669569193960722,
        "decoder_evidence_weight": 1.903526344540437,
        "decoder_label_weight": 0.3263550792595217,
        "decoder_temperature": 0.076477317704128,
        "appearance_positive_gain": 0.17164555961470096,
        "appearance_negative_gain": 0.54,
        "appearance_evidence_boost_gain": 0.24,
        "appearance_evidence_boost_decay": 0.12,
    },
}


def parse_float_list(value: str) -> tuple[float, ...]:
    items = []
    for part in value.split(","):
        part = part.strip()
        if part:
            items.append(float(part))
    return tuple(items)


def preset_config(name: str) -> Config:
    if name not in PRESET_OVERRIDES:
        raise ValueError(f"Unknown preset: {name}")
    return replace(Config(), **PRESET_OVERRIDES[name])


def generate_population(cfg: Config) -> np.ndarray:
    rng = np.random.default_rng(cfg.seed)
    c50 = rng.lognormal(np.log(cfg.c50_mu), cfg.c50_sigma_ln, cfg.n_neurons)
    return np.clip(c50, cfg.min_c50, None)


def naka(c: float | np.ndarray, c50: np.ndarray, n: float, rmax: float) -> np.ndarray:
    c = np.asarray(c)
    return rmax * (c**n) / (c**n + c50**n)


def slope(c: float | np.ndarray, c50: np.ndarray, n: float, rmax: float) -> np.ndarray:
    c = np.asarray(c)
    return rmax * n * c ** (n - 1) * c50**n / (c**n + c50**n) ** 2


def compute_gains(c50_base: np.ndarray, cfg: Config) -> np.ndarray:
    drive = naka(cfg.adaptor, c50_base, cfg.exponent, cfg.rmax) ** cfg.gain_exponent
    drive /= drive.max() + 1e-12
    gains = 1.0 - cfg.gain_depth * drive
    if cfg.redistribution_strength > 0:
        reserve = 1.0 - drive
        reserve /= reserve.max() + 1e-12
        gains *= 1.0 + cfg.redistribution_strength * reserve
    return np.clip(gains, 0.05, 2.0)


def compute_suppressive_gains(c50_base: np.ndarray, cfg: Config) -> np.ndarray:
    suppressive_c50 = np.clip(c50_base * cfg.suppressive_c50_scale, cfg.min_c50, None)
    drive = naka(cfg.adaptor, suppressive_c50, cfg.exponent, cfg.rmax) ** cfg.suppressive_gain_exponent
    drive /= drive.max() + 1e-12
    gains = 1.0 - cfg.suppressive_gain_depth * drive
    return np.clip(gains, 0.05, 2.0)


def retune_c50(c50_base: np.ndarray, cfg: Config) -> np.ndarray:
    if not cfg.apply_retune or cfg.retune_strength <= 0:
        return c50_base.copy()
    log_c50 = np.log(c50_base)
    log_adaptor = np.log(cfg.adaptor + 1e-9)
    weight = np.exp(-0.5 * ((log_c50 - log_adaptor) / cfg.retune_log_bandwidth) ** 2)
    return np.exp(log_c50 + cfg.retune_strength * weight * (log_adaptor - log_c50))


def apply_adaptation(c50_base: np.ndarray, cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return retune_c50(c50_base, cfg), compute_gains(c50_base, cfg), compute_suppressive_gains(c50_base, cfg)


def normalized_neural_responses(
    c: float,
    response_c50: np.ndarray,
    gains: np.ndarray,
    suppressive_gains: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    stimulus_drive = gains * naka(c, response_c50, cfg.exponent, cfg.rmax)
    if not cfg.use_spatial_normalization:
        return stimulus_drive + cfg.neural_baseline

    suppressive_c50 = np.clip(response_c50 * cfg.suppressive_c50_scale, cfg.min_c50, None)
    center_pool = np.mean(gains * naka(c, response_c50, cfg.exponent, cfg.rmax))
    surround_contrast = float(np.clip(c * cfg.normalization_surround_probe_fraction, 0.0, 1.0))
    surround_pool = np.mean(
        suppressive_gains * naka(surround_contrast, suppressive_c50, cfg.exponent, cfg.rmax)
    )
    denominator = max(
        cfg.normalization_constant
        + cfg.normalization_center_weight * center_pool
        + cfg.normalization_surround_weight * surround_pool,
        1e-9,
    )
    return stimulus_drive / denominator + cfg.neural_baseline


def response_features(
    c: float,
    label_c50: np.ndarray,
    response_c50: np.ndarray,
    gains: np.ndarray,
    suppressive_gains: np.ndarray,
    noise_scale: float,
    cfg: Config,
) -> dict[str, float | np.ndarray]:
    resp = normalized_neural_responses(c, response_c50, gains, suppressive_gains, cfg)
    total = float(np.mean(resp))
    evidence = total
    label_centroid = float(np.exp(np.sum(resp * np.log(label_c50 + 1e-12)) / np.sum(resp)))
    return {
        "response_vector": resp,
        "total_response": total,
        "evidence": evidence,
        "label_centroid": label_centroid,
    }


def build_codebook(
    label_c50: np.ndarray,
    response_c50: np.ndarray,
    gains: np.ndarray,
    suppressive_gains: np.ndarray,
    noise_scale: float,
    cfg: Config,
) -> dict[str, np.ndarray]:
    grid = np.linspace(1e-4, 1.0, cfg.decoder_grid_points)
    responses = []
    evidence = []
    centroid = []
    for c in grid:
        feat = response_features(
            c, label_c50, response_c50, gains, suppressive_gains, noise_scale, cfg
        )
        responses.append(feat["response_vector"])
        evidence.append(feat["evidence"])
        centroid.append(feat["label_centroid"])
    return {
        "contrast": grid,
        "response_matrix": np.stack(responses, axis=0),
        "evidence": np.asarray(evidence),
        "label_centroid": np.asarray(centroid),
    }

def decode_from_codebook(
    obs: dict[str, float | np.ndarray],
    codebook: dict[str, np.ndarray],
    cfg: Config,
) -> tuple[float, np.ndarray]:
    # Match the full population pattern so c50 retuning creates a labeled-line
    # mismatch when the decoder still assumes the pre-adaptation codebook.
    log_response_err = np.log(obs["response_vector"] + 1e-12)[None, :] - np.log(
        codebook["response_matrix"] + 1e-12
    )
    response_dist = np.mean(log_response_err**2, axis=1)
    log_evidence_err = np.log(obs["evidence"] + 1e-12) - np.log(codebook["evidence"] + 1e-12)
    log_centroid_err = np.log(obs["label_centroid"] + 1e-12) - np.log(codebook["label_centroid"] + 1e-12)
    dist = response_dist + cfg.decoder_evidence_weight * log_evidence_err**2 + cfg.decoder_label_weight * log_centroid_err**2
    posterior = np.exp(-dist / max(cfg.decoder_temperature, 1e-9))
    posterior /= integrate_trapezoid(posterior, codebook["contrast"])
    estimate = float(codebook["contrast"][int(np.argmin(dist))])
    return estimate, posterior


def appearance_from_raw_decoded(
    c: float,
    raw_decoded: float,
    cfg: Config,
    evidence_ratio: float = 1.0,
) -> float:
    if c <= 0:
        return float(raw_decoded)
    log_ratio = np.log(max(raw_decoded, 1e-12) / c)
    if log_ratio >= 0:
        effective_log_ratio = cfg.appearance_positive_gain * log_ratio
    else:
        effective_log_ratio = cfg.appearance_negative_gain * log_ratio
    if cfg.appearance_evidence_boost_gain > 0:
        release = max(0.0, np.log(max(evidence_ratio, 1e-12)))
        low_contrast_weight = np.exp(-c / max(cfg.appearance_evidence_boost_decay, 1e-6))
        effective_log_ratio += cfg.appearance_evidence_boost_gain * release * low_contrast_weight
    return float(c * np.exp(effective_log_ratio))


def mix_decoder_state(
    c50_before: np.ndarray,
    c50_after: np.ndarray,
    gains_after: np.ndarray,
    suppressive_gains_after: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    awareness = float(np.clip(cfg.decoder_awareness, 0.0, 1.0))
    suppressive_awareness = cfg.decoder_suppressive_awareness
    if suppressive_awareness < 0:
        suppressive_awareness = awareness
    suppressive_awareness = float(np.clip(suppressive_awareness, 0.0, 1.0))
    mixed_c50 = np.exp((1.0 - awareness) * np.log(c50_before) + awareness * np.log(c50_after))
    mixed_gains = (1.0 - awareness) * np.ones_like(gains_after) + awareness * gains_after
    mixed_suppressive_gains = (
        (1.0 - suppressive_awareness) * np.ones_like(suppressive_gains_after)
        + suppressive_awareness * suppressive_gains_after
    )
    mixed_noise = (
        (1.0 - awareness) * cfg.encoder_noise_scale_pre
        + awareness * cfg.encoder_noise_scale_post
    )
    # The decoder's assumed channel labels and response templates move together
    # as awareness increases; with awareness=0 they stay locked to the
    # pre-adaptation codebook.
    return mixed_c50, mixed_c50.copy(), mixed_gains, mixed_suppressive_gains, mixed_noise


def phase_locked_signal(
    c: float,
    response_c50: np.ndarray,
    gains: np.ndarray,
    noise_scale: float,
    cfg: Config,
) -> float:
    raw_signal = np.mean(c * slope(c, response_c50, cfg.exponent, cfg.rmax) * gains)
    coherence_gain = (cfg.encoder_noise_scale_pre / max(noise_scale, 1e-9)) ** cfg.eeg_coherence_gain
    return float(cfg.eeg_signal_scale * raw_signal * coherence_gain)


def eeg_broadband_baseline(c: float, noise_scale: float, adapted: bool, cfg: Config) -> float:
    baseline = (cfg.eeg_baseline_offset + cfg.eeg_baseline_slope * np.sqrt(max(c, 0.0))) * noise_scale
    if adapted:
        baseline *= cfg.eeg_post_baseline_scale
    return float(baseline)


def observable_phase_locked(signal: float, cfg: Config) -> float:
    floor = max(cfg.eeg_measurement_floor, 1e-12)
    return float(signal * (signal / (signal + floor)))


def eeg_measurement(
    c: float,
    response_c50: np.ndarray,
    gains: np.ndarray,
    noise_scale: float,
    adapted: bool,
    cfg: Config,
) -> dict[str, float]:
    latent = phase_locked_signal(c, response_c50, gains, noise_scale, cfg)
    baseline = eeg_broadband_baseline(c, noise_scale, adapted, cfg)
    observable = observable_phase_locked(latent, cfg)
    amplitude = baseline + observable
    snr = amplitude / max(baseline, 1e-12)
    return {
        "latent_phase_locked": latent,
        "baseline": baseline,
        "observable_phase_locked": observable,
        "amplitude": amplitude,
        "snr": snr,
    }


def summarize_contrasts(
    contrasts: np.ndarray,
    c50_before: np.ndarray,
    c50_after: np.ndarray,
    gains_after: np.ndarray,
    suppressive_gains_after: np.ndarray,
    decoder_labels: np.ndarray,
    decoder_response_c50: np.ndarray,
    decoder_gains: np.ndarray,
    decoder_suppressive_gains: np.ndarray,
    decoder_noise: float,
    cfg: Config,
) -> tuple[list[dict[str, float]], dict[str, np.ndarray]]:
    gains_before = np.ones_like(c50_before)
    suppressive_gains_before = np.ones_like(c50_before)
    post_codebook = build_codebook(
        decoder_labels,
        decoder_response_c50,
        decoder_gains,
        decoder_suppressive_gains,
        decoder_noise,
        cfg,
    )

    summary_rows = []
    curve_cache = {
        "contrast": [],
        "latent_phase_locked_before": [],
        "latent_phase_locked_after": [],
        "eeg_baseline_before": [],
        "eeg_baseline_after": [],
        "eeg_amplitude_before": [],
        "eeg_amplitude_after": [],
        "eeg_snr_before": [],
        "eeg_snr_after": [],
        "perceived_before": [],
        "perceived_after": [],
    }

    for c in contrasts:
        eeg_before = eeg_measurement(c, c50_before, gains_before, cfg.encoder_noise_scale_pre, False, cfg)
        eeg_after = eeg_measurement(c, c50_after, gains_after, cfg.encoder_noise_scale_post, True, cfg)

        obs_after = response_features(
            c,
            decoder_labels,
            c50_after,
            gains_after,
            suppressive_gains_after,
            cfg.encoder_noise_scale_post,
            cfg,
        )
        obs_before = response_features(
            c,
            c50_before,
            c50_before,
            gains_before,
            suppressive_gains_before,
            cfg.encoder_noise_scale_pre,
            cfg,
        )

        raw_after, _ = decode_from_codebook(obs_after, post_codebook, cfg)
        percept_before = float(c)
        percept_after = appearance_from_raw_decoded(
            c,
            raw_after,
            cfg,
            evidence_ratio=obs_after["evidence"] / max(obs_before["evidence"], 1e-12),
        )

        row = {
            "contrast": float(c),
            "latent_phase_locked_before": eeg_before["latent_phase_locked"],
            "latent_phase_locked_after": eeg_after["latent_phase_locked"],
            "baseline_before": eeg_before["baseline"],
            "baseline_after": eeg_after["baseline"],
            "eeg_amplitude_before": eeg_before["amplitude"],
            "eeg_amplitude_after": eeg_after["amplitude"],
            "eeg_amplitude_ratio": eeg_after["amplitude"] / max(eeg_before["amplitude"], 1e-12),
            "eeg_snr_before": eeg_before["snr"],
            "eeg_snr_after": eeg_after["snr"],
            "eeg_snr_ratio": eeg_after["snr"] / max(eeg_before["snr"], 1e-12),
            "perceived_before": percept_before,
            "perceived_after": percept_after,
            "perceived_ratio": percept_after / max(percept_before, 1e-12),
            "perceived_shift": percept_after - percept_before,
            "decoder_observed_evidence_after": obs_after["evidence"],
            "decoder_observed_centroid_after": obs_after["label_centroid"],
        }
        summary_rows.append(row)

        curve_cache["contrast"].append(float(c))
        curve_cache["latent_phase_locked_before"].append(eeg_before["latent_phase_locked"])
        curve_cache["latent_phase_locked_after"].append(eeg_after["latent_phase_locked"])
        curve_cache["eeg_baseline_before"].append(eeg_before["baseline"])
        curve_cache["eeg_baseline_after"].append(eeg_after["baseline"])
        curve_cache["eeg_amplitude_before"].append(eeg_before["amplitude"])
        curve_cache["eeg_amplitude_after"].append(eeg_after["amplitude"])
        curve_cache["eeg_snr_before"].append(eeg_before["snr"])
        curve_cache["eeg_snr_after"].append(eeg_after["snr"])
        curve_cache["perceived_before"].append(percept_before)
        curve_cache["perceived_after"].append(percept_after)

    return summary_rows, {k: np.asarray(v) for k, v in curve_cache.items()}


def run_model(cfg: Config) -> dict:
    c50_before = generate_population(cfg)
    c50_after, gains_after, suppressive_gains_after = apply_adaptation(c50_before, cfg)
    decoder_labels, decoder_response_c50, decoder_gains, decoder_suppressive_gains, decoder_noise = mix_decoder_state(
        c50_before, c50_after, gains_after, suppressive_gains_after, cfg
    )

    curve_contrasts = np.linspace(1e-3, 1.0, cfg.contrast_grid_points)
    _, curve_cache = summarize_contrasts(
        curve_contrasts,
        c50_before,
        c50_after,
        gains_after,
        suppressive_gains_after,
        decoder_labels,
        decoder_response_c50,
        decoder_gains,
        decoder_suppressive_gains,
        decoder_noise,
        cfg,
    )
    summary_rows, _ = summarize_contrasts(
        np.asarray(cfg.summary_contrasts, dtype=float),
        c50_before,
        c50_after,
        gains_after,
        suppressive_gains_after,
        decoder_labels,
        decoder_response_c50,
        decoder_gains,
        decoder_suppressive_gains,
        decoder_noise,
        cfg,
    )

    return {
        "config": asdict(cfg),
        "population": {
            "c50_median_before": float(np.median(c50_before)),
            "c50_median_after": float(np.median(c50_after)),
            "c50_mean_before": float(np.mean(c50_before)),
            "c50_mean_after": float(np.mean(c50_after)),
            "mean_gain_after": float(np.mean(gains_after)),
            "mean_suppressive_gain_after": float(np.mean(suppressive_gains_after)),
            "decoder_awareness": float(cfg.decoder_awareness),
            "decoder_suppressive_awareness": float(
                cfg.decoder_awareness
                if cfg.decoder_suppressive_awareness < 0
                else cfg.decoder_suppressive_awareness
            ),
            "decoder_noise_scale": float(decoder_noise),
        },
        "curves": {k: v.tolist() for k, v in curve_cache.items()},
        "summary": summary_rows,
        "c50_samples": {
            "before": c50_before.tolist(),
            "after": c50_after.tolist(),
        },
    }


def plot_results(results: dict, cfg: Config) -> None:
    curves = results["curves"]
    c50_before = np.asarray(results["c50_samples"]["before"])
    c50_after = np.asarray(results["c50_samples"]["after"])
    contrasts = np.asarray(curves["contrast"])
    amp_ratio = np.asarray(curves["eeg_amplitude_after"]) / np.maximum(np.asarray(curves["eeg_amplitude_before"]), 1e-12)
    snr_ratio = np.asarray(curves["eeg_snr_after"]) / np.maximum(np.asarray(curves["eeg_snr_before"]), 1e-12)
    percept_ratio = np.asarray(curves["perceived_after"]) / np.maximum(np.asarray(curves["perceived_before"]), 1e-12)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    ax = axes.ravel()

    ax[0].hist(c50_before, bins=60, alpha=0.6, label="before", color="tab:blue")
    ax[0].hist(c50_after, bins=60, histtype="step", linewidth=1.3, label="after", color="tab:orange")
    ax[0].axvline(cfg.adaptor, color="black", linestyle="--", linewidth=0.9)
    ax[0].set_title("V1 c50 Population")
    ax[0].set_xlabel("c50")
    ax[0].legend(fontsize=8)

    ax[1].plot(contrasts, curves["latent_phase_locked_before"], color="tab:blue", label="before")
    ax[1].plot(contrasts, curves["latent_phase_locked_after"], color="tab:orange", linestyle="--", label="after")
    ax[1].set_title("Latent Phase-Locked Signal")
    ax[1].set_xlabel("Probe contrast")
    ax[1].legend(fontsize=8)

    ax[2].plot(contrasts, curves["eeg_amplitude_before"], color="tab:blue", label="amp before")
    ax[2].plot(contrasts, curves["eeg_amplitude_after"], color="tab:orange", linestyle="--", label="amp after")
    ax[2].plot(contrasts, curves["eeg_baseline_before"], color="tab:blue", alpha=0.35, linestyle=":")
    ax[2].plot(contrasts, curves["eeg_baseline_after"], color="tab:orange", alpha=0.35, linestyle=":")
    ax[2].set_title("Measured EEG Amplitude")
    ax[2].set_xlabel("Probe contrast")
    ax[2].legend(fontsize=8)

    ax[3].plot(contrasts, curves["eeg_snr_before"], color="tab:blue", label="SNR before")
    ax[3].plot(contrasts, curves["eeg_snr_after"], color="tab:orange", linestyle="--", label="SNR after")
    ax[3].set_title("Measured EEG SNR")
    ax[3].set_xlabel("Probe contrast")
    ax[3].legend(fontsize=8)

    ax[4].plot(contrasts, contrasts, color="0.6", linestyle=":", label="identity")
    ax[4].plot(contrasts, curves["perceived_before"], color="tab:blue", label="before")
    ax[4].plot(contrasts, curves["perceived_after"], color="tab:orange", linestyle="--", label="after")
    ax[4].set_title("Decoded Appearance")
    ax[4].set_xlabel("Physical contrast")
    ax[4].set_ylabel("Estimated contrast")
    ax[4].legend(fontsize=8)

    ax[5].plot(contrasts, amp_ratio, color="tab:green", label="EEG amplitude ratio")
    ax[5].plot(contrasts, snr_ratio, color="tab:red", label="EEG SNR ratio")
    ax[5].plot(contrasts, percept_ratio, color="tab:purple", label="Percept ratio")
    ax[5].axhline(1.0, color="black", linestyle=":", linewidth=0.9)
    ax[5].set_title("After / Before Ratios")
    ax[5].set_xlabel("Probe contrast")
    ax[5].legend(fontsize=8)

    fig.suptitle("Contrast Linking Model: Encoder, EEG Measurement, Labeled-Line Decoder", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    if cfg.save_figure:
        fig.savefig(cfg.save_figure, dpi=200, bbox_inches="tight")
    if cfg.plot:
        plt.show()
    else:
        plt.close(fig)

    if results["summary"]:
        print("\nKey summary contrasts:")
        for row in results["summary"]:
            print(
                "  "
                f"c={row['contrast']:.2f}  "
                f"amp x={row['eeg_amplitude_ratio']:.3f}  "
                f"snr x={row['eeg_snr_ratio']:.3f}  "
                f"percept x={row['perceived_ratio']:.3f}"
            )


def save_json(results: dict, path: str) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(results, f, indent=2)


def build_argparser(cfg: Config | None = None) -> argparse.ArgumentParser:
    cfg = cfg or Config()
    parser = argparse.ArgumentParser(description="Explicit linking model for appearance and EEG SSVEP")
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_OVERRIDES),
        default="default",
        help="Named parameter preset used as the CLI baseline.",
    )
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--n-neurons", type=int, default=cfg.n_neurons)
    parser.add_argument("--adaptor", type=float, default=cfg.adaptor)
    parser.add_argument("--c50-mu", type=float, default=cfg.c50_mu)
    parser.add_argument("--c50-sigma-ln", type=float, default=cfg.c50_sigma_ln)
    parser.add_argument("--gain-depth", type=float, default=cfg.gain_depth)
    parser.add_argument("--gain-exponent", type=float, default=cfg.gain_exponent)
    parser.add_argument("--redistribution-strength", type=float, default=cfg.redistribution_strength)
    parser.add_argument(
        "--use-spatial-normalization",
        action=argparse.BooleanOptionalAction,
        default=cfg.use_spatial_normalization,
    )
    parser.add_argument("--normalization-constant", type=float, default=cfg.normalization_constant)
    parser.add_argument("--normalization-center-weight", type=float, default=cfg.normalization_center_weight)
    parser.add_argument("--normalization-surround-weight", type=float, default=cfg.normalization_surround_weight)
    parser.add_argument(
        "--normalization-surround-probe-fraction",
        type=float,
        default=cfg.normalization_surround_probe_fraction,
    )
    parser.add_argument("--suppressive-c50-scale", type=float, default=cfg.suppressive_c50_scale)
    parser.add_argument("--suppressive-gain-depth", type=float, default=cfg.suppressive_gain_depth)
    parser.add_argument("--suppressive-gain-exponent", type=float, default=cfg.suppressive_gain_exponent)
    parser.add_argument("--retune-strength", type=float, default=cfg.retune_strength)
    parser.add_argument("--retune-log-bandwidth", type=float, default=cfg.retune_log_bandwidth)
    parser.add_argument("--decoder-awareness", type=float, default=cfg.decoder_awareness)
    parser.add_argument(
        "--decoder-suppressive-awareness",
        type=float,
        default=cfg.decoder_suppressive_awareness,
        help="If negative, reuse --decoder-awareness.",
    )
    parser.add_argument("--decoder-evidence-weight", type=float, default=cfg.decoder_evidence_weight)
    parser.add_argument("--decoder-label-weight", type=float, default=cfg.decoder_label_weight)
    parser.add_argument("--decoder-temperature", type=float, default=cfg.decoder_temperature)
    parser.add_argument("--appearance-positive-gain", type=float, default=cfg.appearance_positive_gain)
    parser.add_argument("--appearance-negative-gain", type=float, default=cfg.appearance_negative_gain)
    parser.add_argument("--appearance-evidence-boost-gain", type=float, default=cfg.appearance_evidence_boost_gain)
    parser.add_argument("--appearance-evidence-boost-decay", type=float, default=cfg.appearance_evidence_boost_decay)
    parser.add_argument("--encoder-noise-scale-post", type=float, default=cfg.encoder_noise_scale_post)
    parser.add_argument("--eeg-signal-scale", type=float, default=cfg.eeg_signal_scale)
    parser.add_argument("--eeg-coherence-gain", type=float, default=cfg.eeg_coherence_gain)
    parser.add_argument("--eeg-baseline-offset", type=float, default=cfg.eeg_baseline_offset)
    parser.add_argument("--eeg-baseline-slope", type=float, default=cfg.eeg_baseline_slope)
    parser.add_argument("--eeg-post-baseline-scale", type=float, default=cfg.eeg_post_baseline_scale)
    parser.add_argument("--eeg-measurement-floor", type=float, default=cfg.eeg_measurement_floor)
    parser.add_argument(
        "--summary-contrasts",
        type=str,
        default=",".join(str(x) for x in cfg.summary_contrasts),
        help="Comma-separated probe contrasts to summarize",
    )
    parser.add_argument("--save-figure", type=str, default="")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--no-retune", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    return Config(
        seed=args.seed,
        n_neurons=args.n_neurons,
        adaptor=args.adaptor,
        c50_mu=args.c50_mu,
        c50_sigma_ln=args.c50_sigma_ln,
        gain_depth=args.gain_depth,
        gain_exponent=args.gain_exponent,
        redistribution_strength=args.redistribution_strength,
        use_spatial_normalization=args.use_spatial_normalization,
        normalization_constant=args.normalization_constant,
        normalization_center_weight=args.normalization_center_weight,
        normalization_surround_weight=args.normalization_surround_weight,
        normalization_surround_probe_fraction=args.normalization_surround_probe_fraction,
        suppressive_c50_scale=args.suppressive_c50_scale,
        suppressive_gain_depth=args.suppressive_gain_depth,
        suppressive_gain_exponent=args.suppressive_gain_exponent,
        retune_strength=args.retune_strength,
        retune_log_bandwidth=args.retune_log_bandwidth,
        apply_retune=not args.no_retune,
        decoder_awareness=args.decoder_awareness,
        decoder_suppressive_awareness=args.decoder_suppressive_awareness,
        decoder_evidence_weight=args.decoder_evidence_weight,
        decoder_label_weight=args.decoder_label_weight,
        decoder_temperature=args.decoder_temperature,
        appearance_positive_gain=args.appearance_positive_gain,
        appearance_negative_gain=args.appearance_negative_gain,
        appearance_evidence_boost_gain=args.appearance_evidence_boost_gain,
        appearance_evidence_boost_decay=args.appearance_evidence_boost_decay,
        encoder_noise_scale_post=args.encoder_noise_scale_post,
        eeg_signal_scale=args.eeg_signal_scale,
        eeg_coherence_gain=args.eeg_coherence_gain,
        eeg_baseline_offset=args.eeg_baseline_offset,
        eeg_baseline_slope=args.eeg_baseline_slope,
        eeg_post_baseline_scale=args.eeg_post_baseline_scale,
        eeg_measurement_floor=args.eeg_measurement_floor,
        plot=not args.no_plots,
        save_figure=args.save_figure,
        save_json=args.save_json,
        summary_contrasts=parse_float_list(args.summary_contrasts),
    )


if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--preset", choices=sorted(PRESET_OVERRIDES), default="default")
    bootstrap_args, _ = bootstrap.parse_known_args()
    parser = build_argparser(preset_config(bootstrap_args.preset))
    args = parser.parse_args()
    cfg = config_from_args(args)
    results = run_model(cfg)
    save_json(results, cfg.save_json)
    plot_results(results, cfg)
