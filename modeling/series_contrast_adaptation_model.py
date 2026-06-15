# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "matplotlib",
#     "numpy",
#     "tqdm",
# ]
# ///

"""Series et al.–style (Section 5.2) contrast adaptation model (simplified)

Variable: Michelson contrast c ∈ [0,1].
Population: N channels with Naka–Rushton CRFs (semi-saturation c50_i, exponent n).
Noise: Poisson-like (Fisher information and likelihood derived from mean rates).
Adaptation (contrast exposure at c_A):
  - Gain control: reduce channel gains proportional to expected drive at c_A (efficient coding / dynamic range normalization).
  - Optional local retuning: shift c50_i fractionally toward c_A (identity change) within a bandwidth in log-contrast space.
  - Optional slope-mass preservation: scale gains so total "slope energy" Σ c * dR/dc is approximately conserved (EEG proxy stability).
Decoding:
  - Likelihood from Poisson model: λ_i(c) = g_i * R_i(c) + baseline.
  - Prior: uniform (can be replaced with naturalistic or adaptive prior based on Fisher info after adaptation).
  - Perceptual readout: posterior mean (or MAP) over contrast; here we use posterior mean.
Outputs:
  - Perceptual CRF before/after (decoded perceived contrast vs physical).
  - EEG proxy CRF: Σ c * dR/dc (before/after).
  - Ratios (after/before) at chosen probe & adaptor contrasts.
  - Fisher information before/after; threshold ratio at adaptor.

This script is structured to facilitate calibration to empirical findings where
perceptual contrast (decoded) decreases (~30%) while EEG amplitude changes little
or shows contrast-dependent pattern.

"""
from __future__ import annotations
import argparse
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
import tqdm  # For progress bars in optimization
import json
import os
from datetime import datetime


@dataclass
class Config:
    seed: int = 1
    n_neurons: int = 5000
    exponent: float = 2.5              # Naka–Rushton exponent
    c50_mu: float = 0.15               # median of log-normal base distribution
    c50_sigma_ln: float = 0.5          # log-space SD
    baseline: float = 0.02             # baseline response (a.u.)
    rmax: float = 1.0                  # unadapted channel max
    adaptor: float = 0.80              # adapting contrast
    probe: float = 0.40                # probe contrast for summary
    secondary_adaptor: float = 0.80    # secondary contrast for comparison (different from probe)
    apply_retune: bool = True
    retune_strength: float = 0.85      # increased fraction shift toward adaptor (local) - stronger effects
    retune_log_bandwidth: float = 0.4  # narrower bandwidth for more localized retuning
    gain_depth: float = 0.98           # very high fractional gain reduction for strong adaptation
    gain_exponent: float = 1.4         # higher exponent for stronger gain effects
    preserve_slope_mass: bool = False   # disable by default for stronger effects
    decoder_beta: float = 8.0          # higher perceptual decoder weight for stronger perceptual effects
    prior_adaptive_alpha: float = 0.0  # 0=uniform prior; >0 weight Fisher info^alpha
    contrast_grid_points: int = 120    # for CRF evaluation
    posterior_resolution: int = 400    # for decoding likelihood grid
    noise_scale: float = 1.0           # multiplicative on mean for Poisson variance
    plot: bool = True
    plot_combined: bool = True        # if True, gather all diagnostics into a single multi-panel figure
    plot_xaxis_log: bool = False      # if True, use log scale for x-axis in CRF plots; if False, use linear scale
    # Calibration targets
    target_eeg_probe: float = 1.00     # desired EEG ratio at probe (no change - empirical finding)
    target_eeg_secondary: float = 1.00 # desired EEG ratio at secondary (no change - empirical finding)
    min_percept_reduction: float = 0.70 # percept ratio should be <= this (i.e. >=30% reduction)
    calibrate: bool = True          # enabled by default; use --no-calibrate for a quick run
    save_calibration: bool = True     # save calibration results to file
    load_calibration: str = ""        # path to calibration file to load; empty string = don't load
    calibration_dir: str = "calibration_results"  # directory to save calibration results
    # Retuning / numerical safety
    min_c50: float = 1e-4              # enforce strictly positive c50
    # Envelope modulation of gain depth vs adaptor contrast (to allow mid-contrast dips)
    gain_envelope: bool = False        # disabled for stronger adaptation effects at all contrasts
    gain_envelope_sigma_log: float = 0.5  # width of Gaussian envelope in log contrast
    # Slope preservation toggle and settings
    enable_slope_preservation: bool = True   # enabled to maintain EEG stability (empirical pattern)
    slope_preserve_factor: float = 0.3      # strong preservation to minimize EEG changes
    # Diagnostic adaptor sweep
    sweep_adaptors: bool = True
    sweep_points: int = 15
    # Time-course dynamics (feature: reduction at mid contrast, flat at high contrast)
    timecourse_enable: bool = True
    timecourse_contrasts: tuple = (0.40, 0.80)   # contrasts to simulate adaptation dynamics
    timecourse_duration: float = 30.0            # seconds
    timecourse_fs: int = 1000                     # samples per second
    timecourse_tau: float = 4.0                  # time constant (s) of approach to asymptote
    timecourse_depth_base: float = 0.55          # base gain depth used in dynamic envelope
    timecourse_center: float = 0.50              # center contrast of maximal dynamic adaptation
    timecourse_sigma: float = 0.15               # width of dynamic depth envelope (contrast units)
    timecourse_partial_preserve: float = 0.5     # fraction of slope preservation applied dynamically (0 none,1 full)
    # Optimization flag
    optimize: bool = False

# ---------------- Core functions ----------------

def generate_population(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    mu_ln = np.log(cfg.c50_mu)
    c50 = rng.lognormal(mean=mu_ln, sigma=cfg.c50_sigma_ln, size=cfg.n_neurons)
    c50 = np.clip(c50, cfg.min_c50, None)
    return c50

def naka(c, c50, n, rmax):
    c = np.asarray(c)
    return rmax * (c**n)/(c**n + c50**n)

def slope(c, c50, n, rmax):
    # dR/dc
    return rmax * n * c**(n-1) * c50**n / (c**n + c50**n)**2

def eeg_proxy(c, c50, n, rmax):
    # analytic SSVEP-like amplitude ~ sum c * dR/dc
    return np.sum(c * slope(c, c50, n, rmax))

def percept_decoder(c, c50, cfg: Config):
    # Weighted population response (identity sensitive) – average response weighted by 1/c50^beta
    r = naka(c, c50, cfg.exponent, cfg.rmax) + cfg.baseline
    w = 1.0 / (c50**cfg.decoder_beta)
    return np.sum(w * r)/np.sum(w)

# Fisher Information for contrast variable

def fisher_info(c, c50, cfg: Config):
    lam = naka(c, c50, cfg.exponent, cfg.rmax) + cfg.baseline
    dlam = slope(c, c50, cfg.exponent, cfg.rmax)
    return np.sum((dlam**2)/(lam + 1e-12))

# Adaptation mechanisms

def compute_gains(c50_base, cfg: Config):
    # Drive at adaptor
    R_A = naka(cfg.adaptor, c50_base, cfg.exponent, cfg.rmax)
    drive = R_A**cfg.gain_exponent
    drive /= (drive.max() + 1e-12)
    depth = cfg.gain_depth
    if cfg.gain_envelope:
        logA = np.log(cfg.adaptor + 1e-9)
        log_med = np.log(np.median(c50_base))
        env = np.exp(-0.5 * ((logA - log_med)/cfg.gain_envelope_sigma_log)**2)
        depth = depth * env
    gains = 1 - depth * drive
    return gains

def retune_c50(c50_base, cfg: Config):
    if not cfg.apply_retune or cfg.retune_strength == 0:
        return c50_base
    log_c50 = np.log(c50_base)
    log_A = np.log(cfg.adaptor + 1e-9)
    weight = np.exp(-0.5 * ((log_c50 - log_A)/cfg.retune_log_bandwidth)**2)
    return np.exp(log_c50 + cfg.retune_strength * weight * (log_A - log_c50))

# Apply both

def apply_adaptation(c50_base, cfg: Config):
    c50_ret = retune_c50(c50_base, cfg)
    gains = compute_gains(c50_base, cfg)  # gains tied to original identity (could also use c50_ret)
    
    # Apply slope preservation if enabled
    if cfg.enable_slope_preservation and (cfg.preserve_slope_mass or cfg.slope_preserve_factor > 0):
        slope_before = slope(cfg.adaptor, c50_base, cfg.exponent, cfg.rmax)
        slope_after  = slope(cfg.adaptor, c50_ret, cfg.exponent, cfg.rmax) * gains
        scale_full = (np.sum(slope_before) + 1e-12)/(np.sum(slope_after) + 1e-12)
        # Interpolate between no scaling (1.0) and full preservation (scale_full)
        f = 1.0 if cfg.preserve_slope_mass else np.clip(cfg.slope_preserve_factor,0,1)
        gains *= (1 - f) + f * scale_full
    
    return c50_ret, gains

# Likelihood / posterior decoding of contrast

def decode_contrast(c_true, c50_adapt, gains, cfg: Config):
    # Internal responses (mean)
    lam_true = gains * naka(c_true, c50_adapt, cfg.exponent, cfg.rmax) + cfg.baseline
    # Candidate contrasts grid
    grid = np.linspace(0, 1, cfg.posterior_resolution)
    # Prior
    if cfg.prior_adaptive_alpha > 0:
        fi_vals = np.array([fisher_info(g, c50_adapt, cfg) for g in grid])
        prior = fi_vals**cfg.prior_adaptive_alpha + 1e-12
        prior /= np.trapezoid(prior, grid)
    else:
        prior = np.full_like(grid, 1/len(grid))
    # Log-likelihood (Poisson) using mean responses (deterministic for mean-bias prediction)
    ll = []
    for g in grid:
        lam = gains * naka(g, c50_adapt, cfg.exponent, cfg.rmax) + cfg.baseline
        ll.append(np.sum(lam_true * np.log(lam + 1e-18) - lam))
    ll = np.array(ll)
    ll -= ll.max()
    post = np.exp(ll) * prior
    post /= np.trapezoid(post, grid)
    # Posterior mean as percept
    mean_est = np.trapezoid(grid * post, grid)
    return mean_est, grid, post

# Summary metrics at given contrast list

def summarize(c_list, c50_before, c50_after, gains, cfg: Config):
    rows = []
    for c in c_list:
        eeg_b = eeg_proxy(c, c50_before, cfg.exponent, cfg.rmax)
        eeg_a = np.sum(c * slope(c, c50_after, cfg.exponent, cfg.rmax) * gains)
        perc_b = percept_decoder(c, c50_before, cfg)
        # After percept uses adapted identity & gains scaled responses
        r_after = (naka(c, c50_after, cfg.exponent, cfg.rmax) * gains) + cfg.baseline
        w = 1/(c50_after**cfg.decoder_beta)
        perc_a = np.sum(w * r_after)/np.sum(w)
        dec_mean_a, _, _ = decode_contrast(c, c50_after, gains, cfg)
        rows.append(dict(contrast=c,
                         percept_before=perc_b,
                         percept_after=perc_a,
                         percept_ratio=perc_a/perc_b,
                         eeg_before=eeg_b,
                         eeg_after=eeg_a,
                         eeg_ratio=eeg_a/eeg_b,
                         decoded_mean=dec_mean_a,
                         decoded_ratio=dec_mean_a/c if c>0 else np.nan))
    return rows

# ---------------- Main runner ----------------

def run(cfg: Config):
    c50_base = generate_population(cfg)
    c50_adapt, gains = apply_adaptation(c50_base, cfg)
    # Retuning diagnostics
    c50_shift = c50_adapt - c50_base
    shift_stats = dict(mean_shift=float(np.mean(c50_shift)),
                       median_shift=float(np.median(c50_shift)),
                       mean_abs_shift=float(np.mean(np.abs(c50_shift))),
                       frac_positive=float(np.mean(c50_shift>0)))
    contrasts = np.linspace(1e-3, 1.0, cfg.contrast_grid_points)
    eeg_before = [eeg_proxy(c, c50_base, cfg.exponent, cfg.rmax) for c in contrasts]
    eeg_after  = [np.sum(c * slope(c, c50_adapt, cfg.exponent, cfg.rmax) * gains) for c in contrasts]
    perc_before = [percept_decoder(c, c50_base, cfg) for c in contrasts]
    r_after_mat = (naka(contrasts[:,None], c50_adapt[None,:], cfg.exponent, cfg.rmax) * gains[None,:]) + cfg.baseline
    w_after = 1/(c50_adapt**cfg.decoder_beta)
    perc_after = [np.sum(w_after * r_after_mat[i]) / np.sum(w_after) for i in range(len(contrasts))]

    # Fisher info before/after
    fi_before = np.array([fisher_info(c, c50_base, cfg) for c in contrasts])
    fi_after  = np.array([fisher_info(c, c50_adapt, cfg) for c in contrasts])  # (ignores gains in FI; could incorporate)

    # Summaries at probe, adaptor, secondary adaptor if distinct
    contrasts_of_interest = sorted(set([cfg.probe, cfg.adaptor, cfg.secondary_adaptor]))
    summary_rows = summarize(contrasts_of_interest, c50_base, c50_adapt, gains, cfg)

    out = {
        'config': asdict(cfg),
        'summary': summary_rows,
        'mean_gain': float(np.mean(gains)),
        'total_slope_ratio': float(np.sum(slope(cfg.adaptor, c50_adapt, cfg.exponent, cfg.rmax)*gains)/
                                 np.sum(slope(cfg.adaptor, c50_base,  cfg.exponent, cfg.rmax))),
        'retune_shift_stats': shift_stats,
    'gain_depth_effective': float(cfg.gain_depth if not cfg.gain_envelope else cfg.gain_depth * np.exp(-0.5 * ((np.log(cfg.adaptor+1e-9)-np.log(np.median(c50_base)))/cfg.gain_envelope_sigma_log)**2))
    }

    if cfg.plot:
        if cfg.plot_combined:
            panels = []
            # Precompute shared curves
            eeg_ratio_curve = np.array(eeg_after)/np.array(eeg_before)
            perc_ratio_curve = np.array(perc_after)/np.array(perc_before)
            # Optional adaptor sweep data
            sweep_data = None
            if cfg.sweep_adaptors:
                adapt_list = np.linspace(0.1,0.95,cfg.sweep_points)
                eeg_rat=[]; perc_rat=[]
                base_eeg_probe = eeg_proxy(cfg.probe, c50_base, cfg.exponent, cfg.rmax)
                base_perc_probe = percept_decoder(cfg.probe, c50_base, cfg)
                for a in adapt_list:
                    tmp_cfg = Config(**{**cfg.__dict__, **{'adaptor': a, 'plot': False, 'sweep_adaptors': False}})
                    c50_tmp, g_tmp = apply_adaptation(c50_base, tmp_cfg)
                    eeg_a = np.sum(cfg.probe * slope(cfg.probe, c50_tmp, cfg.exponent, cfg.rmax)*g_tmp)
                    r_after = (naka(cfg.probe, c50_tmp, cfg.exponent, cfg.rmax)*g_tmp)+cfg.baseline
                    w_after = 1/(c50_tmp**cfg.decoder_beta)
                    perc_a = np.sum(w_after*r_after)/np.sum(w_after)
                    eeg_rat.append(eeg_a/base_eeg_probe)
                    perc_rat.append(perc_a/base_perc_probe)
                sweep_data = (adapt_list, eeg_rat, perc_rat)
            # Time-course data
            timecourse_data = []
            if cfg.timecourse_enable:
                def dynamic_timecourse(cstim):
                    depth_env = cfg.timecourse_depth_base * np.exp(-0.5 * ((cstim - cfg.timecourse_center)/cfg.timecourse_sigma)**2)
                    R_drive = naka(cstim, c50_base, cfg.exponent, cfg.rmax)
                    drive = R_drive / (R_drive.max() + 1e-12)
                    g_inf = 1 - depth_env * drive
                    slopes_before = slope(cstim, c50_base, cfg.exponent, cfg.rmax)
                    slopes_after_inf = slope(cstim, c50_base, cfg.exponent, cfg.rmax) * g_inf
                    scale_full = (np.sum(slopes_before)+1e-12)/(np.sum(slopes_after_inf)+1e-12)
                    scale_dyn = (1-cfg.timecourse_partial_preserve) + cfg.timecourse_partial_preserve * scale_full
                    g_inf *= scale_dyn
                    t = np.linspace(0, cfg.timecourse_duration, int(cfg.timecourse_duration*cfg.timecourse_fs)+1)
                    g_t = 1 + (g_inf - 1) * (1 - np.exp(-t[:,None]/cfg.timecourse_tau))
                    eeg_base = np.sum(cstim * slopes_before)
                    eeg_t = np.sum(cstim * slope(cstim, c50_base, cfg.exponent, cfg.rmax) * g_t, axis=1)
                    eeg_ratio = eeg_t / eeg_base
                    return cstim, t, eeg_ratio, depth_env, g_inf.mean()
                for cstim in cfg.timecourse_contrasts:
                    timecourse_data.append(dynamic_timecourse(cstim))
            # Determine panel count
            panel_specs = []
            panel_specs.append('c50_dist')
            panel_specs.append('eeg_crf')
            panel_specs.append('perc_crf')
            # panel_specs.append('fi_crf')  # commented out Fisher Info
            panel_specs.append('ratios')
            panel_specs.append('key_bar')
            # if cfg.apply_retune and cfg.retune_strength>0:
            #     panel_specs.extend(['retune_scatter','shift_vs'])  # commented out retune_scatter and shift_vs
            # if sweep_data is not None:
            #     panel_specs.append('sweep')  # commented out adaptor sweep
            if timecourse_data:
                panel_specs.append('timecourse')
            n_panels = len(panel_specs)
            ncols = 3
            nrows = 2
            fig, axes = plt.subplots(nrows, ncols, figsize=(3*ncols, 3.0*nrows))
            axes = np.atleast_2d(axes)
            # Flatten
            ax_list = axes.flatten()
            for idx, spec in enumerate(panel_specs):
                ax = ax_list[idx]
                if spec == 'c50_dist':
                    ax.hist(c50_base, bins=60, alpha=0.6, label='base')
                    ax.hist(c50_adapt, bins=60, histtype='step', linewidth=1.1, label='adapted')
                    ax.axvline(cfg.adaptor, color='gray', linestyle='--')
                    ax.set_xlabel('c50 (contrast)')
                    ax.set_title('c50 distribution'); ax.legend(fontsize=7)
                elif spec == 'eeg_crf':
                    ax.plot(contrasts, eeg_before, label='before', color='darkblue')
                    ax.plot(contrasts, eeg_after, '--', label='after', color='lightblue')
                    if cfg.plot_xaxis_log:
                        ax.set_xscale('log')
                    ax.set_xlabel('Probe contrast')
                    ax.set_title('EEG response for different probes'); ax.legend(fontsize=7)
                elif spec == 'perc_crf':
                    ax.plot(contrasts, perc_before, label='before', color='darkblue')
                    ax.plot(contrasts, perc_after, '--', label='after', color='lightblue')
                    if cfg.plot_xaxis_log:
                        ax.set_xscale('log')
                    ax.set_xlabel('contrast')
                    ax.set_title('Percept decoder'); ax.legend(fontsize=7)
                elif spec == 'fi_crf':
                    ax.plot(contrasts, fi_before/fi_before.max(), label='before', color='darkblue')
                    ax.plot(contrasts, fi_after/fi_after.max(), '--', label='after', color='lightblue')
                    if cfg.plot_xaxis_log:
                        ax.set_xscale('log')
                    ax.set_xlabel('contrast')
                    ax.set_title('Fisher Info'); ax.legend(fontsize=7)
                elif spec == 'ratios':
                    ax.plot(contrasts, eeg_ratio_curve, label='EEG')
                    ax.plot(contrasts, perc_ratio_curve, label='Percept')
                    ax.axhline(1, color='black', linestyle=':', linewidth=0.8)
                    if cfg.plot_xaxis_log:
                        ax.set_xscale('log')
                    ax.set_xlabel('contrast')
                    ax.set_title('After/Before ratios'); ax.legend(fontsize=7)
                elif spec == 'key_bar':
                    labels=[]; eegv=[]; percv=[]
                    for row in summary_rows:
                        labels.append(f"{int(row['contrast']*100)}%")
                        eegv.append(row['eeg_ratio'])
                        percv.append(row['percept_ratio'])
                    x=np.arange(len(labels)); w=0.4
                    ax.bar(x-w/2, eegv, w, label='EEG')
                    ax.bar(x+w/2, percv, w, label='Percept')
                    ax.axhline(1, color='black', linestyle=':', linewidth=0.8)
                    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
                    ax.set_title('Key contrasts'); ax.legend(fontsize=7)
                elif spec == 'retune_scatter':
                    ax.scatter(c50_base, c50_adapt, s=4, alpha=0.25, color='tab:blue', edgecolors='none')
                    lim_low = min(c50_base.min(), c50_adapt.min())
                    lim_high = max(c50_base.max(), c50_adapt.max())
                    ax.plot([lim_low, lim_high],[lim_low, lim_high],'k--',linewidth=0.8)
                    ax.set_xlabel('c50 base (contrast)')
                    ax.set_ylabel('c50 adapted (contrast)')
                    ax.set_title('Retuning scatter')
                elif spec == 'shift_vs':
                    ax.scatter(c50_base, c50_shift, s=4, alpha=0.25, color='tab:orange', edgecolors='none')
                    ax.axhline(0,color='k',linewidth=0.8)
                    ax.set_xlabel('c50 base (contrast)')
                    ax.set_ylabel('c50 shift (contrast)')
                    ax.set_title('Shift vs base')
                elif spec == 'shift_hist':
                    ax.hist(c50_shift, bins=60, color='tab:purple', alpha=0.8)
                    ax.axvline(np.mean(c50_shift), color='white', linestyle='--', linewidth=1)
                    ax.set_xlabel('c50 shift (contrast)')
                    ax.set_title('Shift histogram')
                elif spec == 'sweep':
                    if sweep_data is not None:
                        adapt_list, eeg_rat, perc_rat = sweep_data
                        ax.plot(adapt_list, eeg_rat, label='EEG')
                        ax.plot(adapt_list, perc_rat, label='Percept')
                        ax.axvline(cfg.adaptor, color='gray', linestyle='--', linewidth=0.8)
                        ax.axhline(1, color='gray', linestyle=':')
                        ax.set_ylim(0, 1.3)
                        ax.set_xlabel('adaptor contrast')
                        ax.set_title('Adaptor sweep')
                        ax.legend(fontsize=7)
                    else:
                        ax.text(0.5,0.5,'sweep disabled',ha='center',va='center',fontsize=8)
                elif spec == 'timecourse':
                    for (cstim, t, er, depth_env, gmean) in timecourse_data:
                        gray = [cstim, cstim, cstim]
                        ax.plot(t, er, label=f"{int(cstim*100)}%×{er[-1]:.2f}", color=gray)
                    ax.axhline(1, color='gray', linestyle=':')
                    ax.set_ylim(0, 1)
                    ax.set_xlabel('seconds')
                    ax.set_title('EEG dynamics - constant flicker')
                    ax.legend(fontsize=7)
            # Hide unused axes
            for j in range(n_panels, len(ax_list)):
                ax_list[j].axis('off')
            fig.suptitle('Contrast Adaptation (combined diagnostics)', fontsize=14)
            fig.tight_layout(rect=(0,0,1,0.97))
            plt.show()
        else:
            # Fallback to original multi-figure plotting if not combined
            pass

    return out

# ---------------- Dynamic helpers (exposed) ----------------
def final_dynamic_eeg_ratio(cstim, c50_base, cfg: Config):
    """Analytic final EEG ratio for dynamic adaptation (no retuning) using g_inf only."""
    # depth envelope
    depth_env = cfg.timecourse_depth_base * np.exp(-0.5 * ((cstim - cfg.timecourse_center)/cfg.timecourse_sigma)**2)
    R_drive = naka(cstim, c50_base, cfg.exponent, cfg.rmax)
    drive = R_drive / (R_drive.max() + 1e-12)
    g_inf = 1 - depth_env * drive
    slopes_before = slope(cstim, c50_base, cfg.exponent, cfg.rmax)
    slopes_after_inf = slopes_before * g_inf
    scale_full = (np.sum(slopes_before)+1e-12)/(np.sum(slopes_after_inf)+1e-12)
    scale_dyn = (1-cfg.timecourse_partial_preserve) + cfg.timecourse_partial_preserve * scale_full
    g_inf *= scale_dyn
    eeg_final = np.sum(cstim * slopes_before * g_inf)
    eeg_base = np.sum(cstim * slopes_before)
    return eeg_final / eeg_base

def static_percept_ratio(adaptor_contrast, c50_base, cfg: Config):
    tmp_cfg = Config(**{**cfg.__dict__, **{'adaptor': adaptor_contrast, 'probe': adaptor_contrast, 'plot': False}})
    c50_adapt, gains = apply_adaptation(c50_base, tmp_cfg)
    # percept before
    perc_b = percept_decoder(adaptor_contrast, c50_base, tmp_cfg)
    # percept after (weighted responses with gains)
    r_after = (naka(adaptor_contrast, c50_adapt, tmp_cfg.exponent, tmp_cfg.rmax)*gains)+tmp_cfg.baseline
    w = 1/(c50_adapt**tmp_cfg.decoder_beta)
    perc_a = np.sum(w*r_after)/np.sum(w)
    return perc_a/perc_b

def optimize_parameters(cfg: Config):
    rng = np.random.default_rng(cfg.seed)
    c50_base = generate_population(cfg)
    # Updated targets to match empirical findings: no EEG change, strong perceptual adaptation
    target_eeg_40 = 1.00   # desired EEG ratio at 40% contrast (no change - empirical)
    target_eeg_80 = 1.00   # desired EEG ratio at 80% contrast (no change - empirical)
    target_perc_40 = 0.75  # desired percept ratio at 40% contrast (25% reduction)
    target_perc_80 = 0.75  # desired percept ratio at 80% contrast (25% reduction)
    # Coarse grids (adjusted for new targets)
    grids = {
        'retune_strength': [0.15,0.25,0.35,0.45],          # moderate retuning for selective percept drop
        'retune_log_bandwidth': [0.35,0.45,0.55],          # narrower -> localized retuning
        'gain_depth': [0.40,0.55,0.70,0.85],               # broader range for EEG stability
        'gain_exponent': [0.8,1.0,1.2],                    # vary gain computation
        'decoder_beta': [2.5,3.2,4.0,4.8],                 # higher beta increases identity weighting
        'slope_preserve_factor': [0.4,0.6,0.8,1.0],        # strong slope preservation for EEG stability
        'timecourse_depth_base': [0.50,0.60,0.70,0.80],    # limit depth to avoid over-suppression
        'timecourse_sigma': [0.08,0.12,0.16,0.20],         # envelope width for dynamic adaptation
    }
    keys = list(grids.keys())
    combos = 1
    for k in keys: combos *= len(grids[k])
    best=None; top=[]
    count=0
    for rs in grids['retune_strength']:
        for rbw in grids['retune_log_bandwidth']:
            for gd in grids['gain_depth']:
                for ge in grids['gain_exponent']:
                    for db in grids['decoder_beta']:
                        for spf in grids['slope_preserve_factor']:
                            for tdb in grids['timecourse_depth_base']:
                                for tsig in grids['timecourse_sigma']:
                                    count+=1
                                    test_cfg = Config(**{**cfg.__dict__, **{
                                        'retune_strength': rs,
                                        'retune_log_bandwidth': rbw,
                                        'gain_depth': gd,
                                        'gain_exponent': ge,
                                        'decoder_beta': db,
                                        'slope_preserve_factor': spf,
                                        'timecourse_depth_base': tdb,
                                        'timecourse_sigma': tsig,
                                        'plot': False,
                                        'optimize': False,
                                        'timecourse_enable': False  # speed (dynamic analytic only)
                                    }})
                                    eeg40 = final_dynamic_eeg_ratio(0.40, c50_base, test_cfg)
                                    eeg80 = final_dynamic_eeg_ratio(0.80, c50_base, test_cfg)
                                    perc40 = static_percept_ratio(0.40, c50_base, test_cfg)
                                    perc80 = static_percept_ratio(0.80, c50_base, test_cfg)
                                    # Loss components (symmetric squared errors with penalties for out-of-band)
                                    le40 = (eeg40 - target_eeg_40)**2
                                    le80 = (eeg80 - target_eeg_80)**2
                                    lp40 = (perc40 - target_perc_40)**2
                                    lp80 = (perc80 - target_perc_80)**2
                                    penalty = 0.0
                                    # Penalize EEG40 deviating from 1.0 (no change)
                                    if abs(eeg40 - 1.0) > 0.05: penalty += (abs(eeg40-1.0)-0.05)**2 * 10
                                    # Penalize EEG80 deviating from 1.0 (no change)
                                    if abs(eeg80 - 1.0) > 0.05: penalty += (abs(eeg80-1.0)-0.05)**2 * 10
                                    # Penalize percept outside 0.70–0.80 window
                                    for pval in (perc40, perc80):
                                        if pval > 0.80: penalty += (pval-0.80)**2 * 15
                                        if pval < 0.70: penalty += (0.70-pval)**2 * 15
                                    loss = 2*le40 + 2*le80 + lp40 + lp80 + penalty
                                    row = dict(loss=loss, rs=rs, rbw=rbw, gd=gd, ge=ge, db=db, spf=spf, tdb=tdb, tsig=tsig,
                                               eeg40=eeg40, eeg80=eeg80, perc40=perc40, perc80=perc80)
                                    if best is None or loss < best['loss']: best=row
    if best is None:
        return None, None, c50_base
    refine_ranges = {
        'retune_strength': np.clip(np.linspace(best['rs']-0.03,best['rs']+0.03,5),0.20,0.50),
        'retune_log_bandwidth': np.clip(np.linspace(best['rbw']-0.06,best['rbw']+0.06,5),0.30,0.70),
        'gain_depth': np.clip(np.linspace(best['gd']-0.06,best['gd']+0.06,5),0.40,0.85),
        'decoder_beta': np.clip(np.linspace(best['db']-0.20,best['db']+0.20,5),2.5,4.5),
        'slope_preserve_factor': np.clip(np.linspace(best['spf']-0.10,best['spf']+0.10,5),0.2,1.0),
        'timecourse_depth_base': np.clip(np.linspace(best['tdb']-0.05,best['tdb']+0.05,5),0.50,0.75),
        'timecourse_sigma': np.clip(np.linspace(best['tsig']-0.02,best['tsig']+0.02,5),0.06,0.18),
    }
    best_ref = None
    for rs in refine_ranges['retune_strength']:
        for rbw in refine_ranges['retune_log_bandwidth']:
            for gd in refine_ranges['gain_depth']:
                for db in refine_ranges['decoder_beta']:
                    for spf in refine_ranges['slope_preserve_factor']:
                        for tdb in refine_ranges['timecourse_depth_base']:
                            for tsig in refine_ranges['timecourse_sigma']:
                                test_cfg = Config(**{**cfg.__dict__, **{
                                    'retune_strength': float(rs),
                                    'retune_log_bandwidth': float(rbw),
                                    'gain_depth': float(gd),
                                    'gain_exponent': best['ge'],
                                    'decoder_beta': float(db),
                                    'slope_preserve_factor': float(spf),
                                    'timecourse_depth_base': float(tdb),
                                    'timecourse_sigma': float(tsig),
                                    'plot': False,
                                    'optimize': False,
                                    'timecourse_enable': False
                                }})
                                eeg40 = final_dynamic_eeg_ratio(0.40, c50_base, test_cfg)
                                eeg80 = final_dynamic_eeg_ratio(0.80, c50_base, test_cfg)
                                perc40 = static_percept_ratio(0.40, c50_base, test_cfg)
                                perc80 = static_percept_ratio(0.80, c50_base, test_cfg)
                                le40 = (eeg40 - target_eeg_40)**2
                                le80 = (eeg80 - target_eeg_80)**2
                                lp40 = (perc40 - target_perc_40)**2
                                lp80 = (perc80 - target_perc_80)**2
                                penalty = 0.0
                                # Penalize EEG40 deviating from 1.0 (no change)
                                if abs(eeg40 - 1.0) > 0.05: penalty += (abs(eeg40-1.0)-0.05)**2 * 10
                                # Penalize EEG80 deviating from 1.0 (no change)
                                if abs(eeg80 - 1.0) > 0.05: penalty += (abs(eeg80-1.0)-0.05)**2 * 10
                                # Penalize percept outside 0.70–0.80 window
                                for pval in (perc40, perc80):
                                    if pval > 0.80: penalty += (pval-0.80)**2 * 15
                                    if pval < 0.70: penalty += (0.70-pval)**2 * 15
                                loss = 2*le40 + 2*le80 + lp40 + lp80 + penalty
                                row = dict(loss=loss, rs=rs, rbw=rbw, gd=gd, ge=best['ge'], db=db, spf=spf, tdb=tdb, tsig=tsig,
                                           eeg40=eeg40, eeg80=eeg80, perc40=perc40, perc80=perc80)
                                if best_ref is None or loss < best_ref['loss']:
                                    best_ref=row
    return best, best_ref, c50_base

# ---------------- Calibration ----------------

def save_calibration_results(best_params, all_results, cfg: Config):
    """Save calibration results to JSON file with timestamp."""
    if not cfg.save_calibration:
        return None
    
    # Create calibration directory if it doesn't exist
    os.makedirs(cfg.calibration_dir, exist_ok=True)
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"calibration_{timestamp}.json"
    filepath = os.path.join(cfg.calibration_dir, filename)
    
    # Prepare data to save
    calibration_data = {
        "timestamp": timestamp,
        "best_parameters": best_params,
        "top_15_results": all_results,
        "config_snapshot": {
            "target_eeg_probe": cfg.target_eeg_probe,
            "target_eeg_secondary": cfg.target_eeg_secondary,
            "min_percept_reduction": cfg.min_percept_reduction,
            "probe": cfg.probe,
            "secondary_adaptor": cfg.secondary_adaptor,
            "adaptor": cfg.adaptor
        }
    }
    
    # Save to file
    with open(filepath, 'w') as f:
        json.dump(calibration_data, f, indent=2)
    
    print(f"Calibration results saved to: {filepath}")
    return filepath

def load_calibration_results(filepath: str):
    """Load calibration results from JSON file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Calibration file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    print(f"Loaded calibration results from: {filepath}")
    print(f"Calibration timestamp: {data['timestamp']}")
    
    return data

def list_calibration_files(calibration_dir: str = "calibration_results"):
    """List available calibration files with their timestamps and best results."""
    if not os.path.exists(calibration_dir):
        print(f"Calibration directory not found: {calibration_dir}")
        return []
    
    files = [f for f in os.listdir(calibration_dir) if f.startswith("calibration_") and f.endswith(".json")]
    files.sort(reverse=True)  # Most recent first
    
    print(f"Available calibration files in {calibration_dir}:")
    for i, filename in enumerate(files):
        filepath = os.path.join(calibration_dir, filename)
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            best = data["best_parameters"]
            if best:
                loss = best.get("loss", "N/A")
                eeg_probe = best.get("eeg_probe", "N/A")
                perc_probe = best.get("perc_probe", "N/A")
                print(f"  {i+1}. {filename}")
                print(f"      Timestamp: {data['timestamp']}")
                print(f"      Loss: {loss:.4f}" if isinstance(loss, (int, float)) else f"      Loss: {loss}")
                print(f"      EEG probe ratio: {eeg_probe:.3f}" if isinstance(eeg_probe, (int, float)) else f"      EEG probe ratio: {eeg_probe}")
                print(f"      Percept probe ratio: {perc_probe:.3f}" if isinstance(perc_probe, (int, float)) else f"      Percept probe ratio: {perc_probe}")
            else:
                print(f"  {i+1}. {filename} (no best parameters)")
        except Exception as e:
            print(f"  {i+1}. {filename} (error reading: {e})")
    
    return files

def apply_calibration_to_config(cfg: Config, calibration_data):
    """Apply loaded calibration parameters to configuration."""
    best = calibration_data["best_parameters"]
    if best is None:
        print("No best parameters found in calibration data.")
        return cfg
    
    # Apply the best parameters
    cfg.retune_strength = best['retune_strength']
    cfg.gain_depth = best['gain_depth']
    cfg.gain_exponent = best['gain_exponent']
    cfg.decoder_beta = best['decoder_beta']
    cfg.preserve_slope_mass = best['preserve_slope_mass']
    
    print("Applied calibration parameters:")
    print(f"  retune_strength: {cfg.retune_strength:.3f}")
    print(f"  gain_depth: {cfg.gain_depth:.3f}")
    print(f"  gain_exponent: {cfg.gain_exponent:.3f}")
    print(f"  decoder_beta: {cfg.decoder_beta:.3f}")
    print(f"  preserve_slope_mass: {cfg.preserve_slope_mass}")
    
    return cfg

def calibrate(cfg: Config):
    """Grid search over selected parameters to approach target EEG pattern.
    We vary retune_strength, gain_depth, gain_exponent, decoder_beta, preserve_slope_mass.
    Loss combines squared log-errors for EEG ratios plus penalties for percept not reducing.
    """
    base_params = ['retune_strength','gain_depth','gain_exponent','decoder_beta','preserve_slope_mass']
    grids = {
        'retune_strength': np.linspace(0.10, 0.70, 6),  # expanded range to allow stronger retuning
        'gain_depth':      np.linspace(0.50, 0.95, 6),  # expanded range to allow stronger gain reduction
        'gain_exponent':   [0.8, 1.0, 1.2, 1.4],        # added higher exponent for stronger effects
        'decoder_beta':    [2.0, 3.0, 4.0, 5.0],        # expanded range for stronger identity effects
        'preserve_slope_mass': [False, True],
    }
    best = None
    rows = []
    total = np.prod([len(grids[k]) for k in base_params])
    idx=0
    for rs in tqdm.tqdm(grids['retune_strength'], desc="Calibrating", total=len(grids['retune_strength'])):
        for gd in grids['gain_depth']:
            for ge in grids['gain_exponent']:
                for db in grids['decoder_beta']:
                    for psm in grids['preserve_slope_mass']:
                        idx+=1
                        test_cfg = Config(**{**cfg.__dict__, **{
                            'retune_strength': rs,
                            'gain_depth': gd,
                            'gain_exponent': ge,
                            'decoder_beta': db,
                            'preserve_slope_mass': psm,
                            'plot': False,
                            'calibrate': False
                        }})
                        out = run(test_cfg)
                        # Extract summary rows for probe & secondary
                        smry = {row['contrast']: row for row in out['summary']}
                        if cfg.probe not in smry or cfg.secondary_adaptor not in smry:
                            continue
                        eeg_probe = smry[cfg.probe]['eeg_ratio']
                        eeg_sec   = smry[cfg.secondary_adaptor]['eeg_ratio']
                        perc_probe = smry[cfg.probe]['percept_ratio']
                        perc_sec   = smry[cfg.secondary_adaptor]['percept_ratio']
                        # Loss components
                        lp = (np.log(eeg_probe / cfg.target_eeg_probe))**2
                        ls = (np.log(eeg_sec   / cfg.target_eeg_secondary))**2
                        # Penalty for EEG deviating from 1.0 (no change)
                        penalty_eeg_probe = 0.0 if abs(eeg_probe - 1.0) < 0.05 else (abs(eeg_probe-1.0)-0.05)**2 * 15
                        penalty_eeg_sec = 0.0 if abs(eeg_sec - 1.0) < 0.05 else (abs(eeg_sec-1.0)-0.05)**2 * 15
                        # Penalty if percept reduction insufficient (more aggressive)
                        penalty_perc = 0.0
                        for pr in (perc_probe, perc_sec):
                            if pr > cfg.min_percept_reduction:
                                penalty_perc += (pr - cfg.min_percept_reduction)**2 * 20
                        loss = lp + ls + penalty_eeg_probe + penalty_eeg_sec + penalty_perc
                        row = dict(loss=loss, retune_strength=rs, gain_depth=gd, gain_exponent=ge,
                                   decoder_beta=db, preserve_slope_mass=psm,
                                   eeg_probe=eeg_probe, eeg_secondary=eeg_sec,
                                   perc_probe=perc_probe, perc_secondary=perc_sec)
                        rows.append(row)
                        if best is None or loss < best['loss']:
                            best = row
    rows.sort(key=lambda r: r['loss'])
    
    # Save calibration results if requested
    if cfg.save_calibration:
        save_calibration_results(best, rows[:15], cfg)
    
    return best, rows[:15]

# --------------- CLI ---------------
def parse_args():
    parser = argparse.ArgumentParser(description="Series-style contrast adaptation model")
    parser.add_argument("--no-calibrate", action="store_true", help="Skip the calibration sweep")
    parser.add_argument("--no-plots", action="store_true", help="Run without plotting")
    parser.add_argument("--no-sweep", action="store_true", help="Skip the diagnostic adaptor sweep")
    parser.add_argument("--load-calibration", default="", help="Load parameters from a calibration JSON file")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    cfg.calibrate = not args.no_calibrate
    cfg.plot = not args.no_plots
    cfg.sweep_adaptors = not args.no_sweep
    cfg.load_calibration = args.load_calibration
    
    # Load calibration results if specified
    if cfg.load_calibration:
        try:
            calibration_data = load_calibration_results(cfg.load_calibration)
            cfg = apply_calibration_to_config(cfg, calibration_data)
        except FileNotFoundError as e:
            print(f"Warning: {e}")
            print("Continuing with default parameters...")
            print("\nTo see available calibration files, you can call:")
            print("list_calibration_files()")
    
    if cfg.optimize:
        coarse_best, refined_best, base_pop = optimize_parameters(cfg)
        if coarse_best is None:
            print('Optimization failed: no parameter combination evaluated.')
        else:
            print('Coarse best:', {k:round(v,4) if isinstance(v,float) else v for k,v in coarse_best.items()})
            if refined_best is not None:
                print('Refined best:', {k:round(v,4) if isinstance(v,float) else v for k,v in refined_best.items()})
                use = refined_best
            else:
                print('Refine step skipped (no coarse best).')
                use = coarse_best
            cfg.retune_strength = float(use['rs'])
            cfg.retune_log_bandwidth = float(use['rbw'])
            cfg.gain_depth = float(use['gd'])
            cfg.gain_exponent = float(use['ge'])
            cfg.decoder_beta = float(use['db'])
            cfg.slope_preserve_factor = float(use['spf'])
            cfg.timecourse_depth_base = float(use['tdb'])
            cfg.timecourse_sigma = float(use['tsig'])
            cfg.timecourse_enable = True
            cfg.plot = True
    if cfg.calibrate:
        best, top = calibrate(cfg)
        print('Calibration best:')
        print(best)
        if best is not None:
            # Re-run with best parameters and plotting
            cfg.retune_strength = best['retune_strength']
            cfg.gain_depth = best['gain_depth']
            cfg.gain_exponent = best['gain_exponent']
            cfg.decoder_beta = best['decoder_beta']
            cfg.preserve_slope_mass = best['preserve_slope_mass']
        else:
            print('Calibration failed to find a solution; using initial parameters.')
    results = run(cfg)
    print('Summary rows:')
    for r in results['summary']:
        print({k: round(v,4) if isinstance(v,float) else v for k,v in r.items()})
    print(f"Mean gain: {results['mean_gain']:.3f}  Total slope ratio: {results['total_slope_ratio']:.3f}")


if __name__ == '__main__':
    main()
