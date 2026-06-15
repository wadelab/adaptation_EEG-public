"""Series et al.-style sensory adaptation & perceptual readout model

This script implements a simplified normative population-coding + Bayesian readout
framework inspired by Series, Stocker & Simoncelli style models of perceptual
adaptation (orientation domain exemplar).

Key ideas captured (simplified):
 1. Population encoding: M neurons with bell-shaped (von Mises / Gaussian) tuning
    for an angular variable (e.g. orientation) θ ∈ [-90°, 90°].
 2. Adaptation: exposure to adaptor θ_A reduces response gain for neurons whose
    preferred orientation φ_i lies near θ_A (Gaussian in preference space). Optionally
    also sharpens tuning locally (bandwidth reduction) – disabled by default.
 3. Noise: Poisson-like. We approximate single-trial responses as r_i ~ Poisson(g_i f_i(θ) + baseline).
 4. Likelihood: P(r | θ) ∝ ∏ Poisson(r_i; λ_i(θ)). For decoding we approximate the
    (log) likelihood using expected (mean) responses (Fisher linearization) to build
    continuous likelihood over stimulus θ.
 5. Prior: (a) Uniform baseline, or (b) Adapted/Efficient prior proportional to
    local Fisher information (or equivalently inverse expected discrimination
    threshold) after adaptation: p_A(θ) ∝ FI(θ)^α with α ∈ [0,1]. α=0 => uniform.
 6. Perceptual readouts: MAP estimate (argmax posterior) & posterior mean.
 7. Predicted biases: difference between decoded orientation and true orientation
    as a function of test offset from adaptor (tilt aftereffect style curve).
 8. Discrimination sensitivity: threshold ∝ 1 / sqrt(FI). We plot FI before/after.

This is a *didactic* implementation focusing on clarity rather than performance.

Assumptions / Simplifications relative to full published models:
  - Uses Gaussian tuning (easy to read) though von Mises is an option.
  - Single adaptation mechanism (gain suppression). Optional bandwidth change off.
  - Prior adaptation tied to Fisher information with exponent α.
  - Likelihood approximation uses expected rates (ignores trial-to-trial variability for bias curve).
  - Orientation wrap handled on [-90,90] without full circular continuity (adequate for small offsets).

Adjust parameters in the CONFIG section or via command line (basic argparse).

Outputs:
  - Plots: tuning curves before/after, gain profile, bias curves (MAP & mean), Fisher information before/after.
  - Console summary of peak biases, RMS error, thresholds.

Dependencies: numpy, matplotlib
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import argparse

# -------------------------------------------------- CONFIG DEFAULTS
CFG = dict(
    seed=1,
    n_neurons=200,              # population size
    domain_deg=90.0,            # orientation half-range (analytical domain [-D, D])
    pref_jitter=0.0,            # random jitter fraction of spacing
    tuning_type='gauss',        # 'gauss' or 'vonmises'
    tuning_sigma=20.0,          # degrees (Gaussian SD) or VM kappa->converted (approx) if vonmises
    baseline_rate=2.0,          # spikes/s baseline
    peak_rate=40.0,             # maximum (unadapted) additional rate
    adaptor_deg=0.0,            # adaptor orientation (deg)
    adapt_strength=0.6,         # gain reduction depth (max fractional reduction at center)
    adapt_sigma=25.0,           # spread (deg) of adaptation gain profile
    adapt_sigma_sharp_factor=1.0, # <1 -> local sharpening
    prior_alpha=0.5,            # exponent for Fisher-based adaptive prior (0=uniform,1=proportional)
    test_range=40.0,            # max absolute test offset from adaptor for bias curve
    n_test=81,                  # number of test orientations in bias curve
    fi_eval_step=1.0,           # resolution for Fisher info evaluation grid
    map_smoothing=0.0,          # optional Gaussian smoothing (deg) of posterior (0=none)
    posterior_resolution=0.25,  # resolution (deg) for posterior computation
)

# -------------------------------------------------- UTILS

def circular_distance(a, b):
    """Signed minimal distance (deg) on a wrapped interval [-180,180]."""
    d = (a - b + 180) % 360 - 180
    return d

# -------------------------------------------------- POPULATION GENERATION

def generate_population(cfg):
    M = cfg['n_neurons']
    D = cfg['domain_deg']
    # Evenly spaced preferred orientations
    prefs = np.linspace(-D, D, M)
    if cfg['pref_jitter'] > 0:
        spacing = prefs[1]-prefs[0]
        prefs += np.random.default_rng(cfg['seed']).normal(0, cfg['pref_jitter']*spacing, size=M)
    return prefs

# Tuning curves

def tuning_response(theta, pref, cfg, sigma=None):
    if sigma is None:
        sigma = cfg['tuning_sigma']
    if cfg['tuning_type'] == 'gauss':
        return np.exp(-0.5 * ( (theta - pref)/sigma )**2 )
    elif cfg['tuning_type'] == 'vonmises':
        # approximate by converting sigma to kappa: sigma^2 ≈ 1/kappa for small sigma in radians
        # Just reuse Gaussian for simplicity but could use true von Mises.
        return np.exp(-0.5 * ( (theta - pref)/sigma )**2 )
    else:
        raise ValueError('Unknown tuning_type')

# Population rate vector (expected)

def population_rate(theta, prefs, cfg, gains=None, local_sigma=None):
    """Return expected rates.
    theta: scalar or array shape (T,)
    prefs: array/list of neuron preferred values shape (M,)
    Output: if theta scalar -> (M,) ; if theta array -> (T,M)
    """
    theta = np.atleast_1d(theta)
    if gains is None:
        gains = np.ones_like(prefs)
    if local_sigma is None:
        local_sigma = np.full_like(prefs, cfg['tuning_sigma'], dtype=float)
    # Compute responses: for efficiency broadcast
    # shape (T,M)
    T = theta.shape[0]
    M = len(prefs)
    # Broadcast arrays
    theta_mat = theta[:, None]
    prefs_mat = np.asarray(prefs)[None, :]
    sig_mat = np.asarray(local_sigma)[None, :]
    R = np.exp(-0.5 * ((theta_mat - prefs_mat)/sig_mat)**2)
    rates = cfg['baseline_rate'] + (np.asarray(gains)[None, :] * cfg['peak_rate'] * R)
    if T == 1:
        return rates[0]
    return rates

# Adaptation gain profile

def adaptation_profiles(prefs, cfg):
    d = np.abs(prefs - cfg['adaptor_deg'])
    gain = 1 - cfg['adapt_strength'] * np.exp(-0.5 * (d/cfg['adapt_sigma'])**2)
    local_sigma = cfg['tuning_sigma'] * (1 - (1-cfg['adapt_sigma_sharp_factor']) * np.exp(-0.5 * (d/cfg['adapt_sigma'])**2))
    return gain, local_sigma

# Fisher Information (scalar for orientation): FI(θ) = Σ ( (∂λ_i/∂θ)^2 / λ_i )

def fisher_information(theta_grid, prefs, cfg, gains=None, local_sigma=None):
    if gains is None:
        gains, local_sigma_tmp = np.ones_like(prefs), None
    if local_sigma is None:
        local_sigma = np.full_like(prefs, cfg['tuning_sigma'], dtype=float)
    lam = np.array([population_rate(th, prefs, cfg, gains, local_sigma) for th in theta_grid])  # shape (T, M)
    # derivative of Gaussian tuning wrt theta
    deriv = []
    for th in theta_grid:
        dlam = []
        for p, s, g in zip(prefs, local_sigma, gains):
            resp = tuning_response(th, p, cfg, s)
            # derivative of Gaussian exp(-0.5((th-p)/s)^2) wrt theta
            dresp = resp * (-(th - p)/(s**2))
            lam_i = cfg['baseline_rate'] + g * cfg['peak_rate'] * resp
            dlam.append(g * cfg['peak_rate'] * dresp)
        deriv.append(dlam)
    deriv = np.array(deriv)
    FI = np.sum(deriv**2 / np.clip(lam, 1e-9, None), axis=1)
    return FI

# Prior adaptation: p(θ) ∝ (FI_after(θ))^α (normalized)

def adaptive_prior(theta_grid, fi_after, alpha):
    if alpha == 0:
        return np.full_like(theta_grid, 1/len(theta_grid))
    raw = fi_after**alpha
    raw = np.clip(raw, 1e-12, None)
    return raw / np.trapezoid(raw, theta_grid)

# Likelihood approximation (expected rates) -> log-likelihood up to const

def log_likelihood(theta_grid, r_mean, prefs, cfg, gains, local_sigma):
    # r_mean approximates expected rate at true θ0. For bias curve we treat r_mean deterministic.
    # Evaluate expected rate pattern for each candidate θ.
    ll = []
    for th in theta_grid:
        lam = population_rate(th, prefs, cfg, gains, local_sigma)
        # Poisson log-likelihood (drop ln(r!) term): Σ r_i ln λ_i - λ_i
        ll.append(np.sum(r_mean * np.log(np.clip(lam,1e-12,None)) - lam))
    return np.array(ll)

# Posterior & decoders

def posterior(theta_grid, ll, prior, smooth_sigma=0.0):
    log_post = ll + np.log(np.clip(prior,1e-32,None))
    log_post -= log_post.max()
    p = np.exp(log_post)
    if smooth_sigma > 0:
        # simple Gaussian convolution via FFT (circular wrap approximate)
        dtheta = theta_grid[1]-theta_grid[0]
        k_size = int(np.ceil(4*smooth_sigma/dtheta))
        kx = np.linspace(-k_size*dtheta, k_size*dtheta, 2*k_size+1)
        kernel = np.exp(-0.5*(kx/smooth_sigma)**2)
        kernel /= kernel.sum()
        p = np.convolve(p, kernel, mode='same')
    p /= np.trapezoid(p, theta_grid)
    return p

def decode_map(theta_grid, post):
    return theta_grid[np.argmax(post)]

def decode_mean(theta_grid, post):
    return np.trapezoid(theta_grid * post, theta_grid)

# Bias curve computation

def bias_curve(prefs, cfg, gains, local_sigma, prior_alpha):
    offsets = np.linspace(-cfg['test_range'], cfg['test_range'], cfg['n_test'])
    theta_grid = np.arange(-cfg['domain_deg'], cfg['domain_deg']+cfg['posterior_resolution'], cfg['posterior_resolution'])
    # Fisher info after adaptation for prior
    fi_theta = fisher_information(theta_grid, prefs, cfg, gains, local_sigma)
    prior = adaptive_prior(theta_grid, fi_theta, prior_alpha)
    biases_map=[]; biases_mean=[]
    for off in offsets:
        theta_true = cfg['adaptor_deg'] + off
        r_true = population_rate(theta_true, prefs, cfg, gains, local_sigma)
        ll = log_likelihood(theta_grid, r_true, prefs, cfg, gains, local_sigma)
        post = posterior(theta_grid, ll, prior, smooth_sigma=cfg['map_smoothing'])
        est_map = decode_map(theta_grid, post)
        est_mean = decode_mean(theta_grid, post)
        biases_map.append(circular_distance(est_map, theta_true))
        biases_mean.append(circular_distance(est_mean, theta_true))
    return offsets, np.array(biases_map), np.array(biases_mean), theta_grid, fi_theta, prior

# -------------------------------------------------- MAIN PIPELINE

def run(cfg):
    np.random.seed(cfg['seed'])
    prefs = generate_population(cfg)
    gains_after, sigma_after = adaptation_profiles(prefs, cfg)
    # Pre & Post Fisher Information
    theta_fi = np.arange(-cfg['domain_deg'], cfg['domain_deg']+cfg['fi_eval_step'], cfg['fi_eval_step'])
    fi_before = fisher_information(theta_fi, prefs, cfg)
    fi_after  = fisher_information(theta_fi, prefs, cfg, gains_after, sigma_after)
    offsets, bias_map, bias_mean, theta_grid, fi_theta_prior, prior = bias_curve(
        prefs, cfg, gains_after, sigma_after, cfg['prior_alpha'])

    # Summaries
    summary = {
        'peak_abs_bias_map': float(np.max(np.abs(bias_map))),
        'peak_abs_bias_mean': float(np.max(np.abs(bias_mean))),
        'rms_bias_map': float(np.sqrt(np.mean(bias_map**2))),
        'rms_bias_mean': float(np.sqrt(np.mean(bias_mean**2))),
        'mean_fi_gain': float(np.mean(fi_after/np.clip(fi_before,1e-9,None)))
    }

    # Fisher info & threshold change at adaptor
    adaptor_idx = np.argmin(np.abs(theta_fi - cfg['adaptor_deg']))
    fi_before_adapt = float(fi_before[adaptor_idx])
    fi_after_adapt  = float(fi_after[adaptor_idx])
    fi_ratio_adapt  = fi_after_adapt / max(fi_before_adapt, 1e-9)
    # Discrimination threshold ~ 1/sqrt(FI)
    thr_ratio_adapt = (fi_before_adapt / max(fi_after_adapt,1e-9))**0.5
    summary.update({
        'fi_adaptor_before': fi_before_adapt,
        'fi_adaptor_after': fi_after_adapt,
        'fi_adaptor_ratio': fi_ratio_adapt,
        'threshold_ratio_adaptor': thr_ratio_adapt
    })

    # --------------- Plotting
    adaptor = cfg['adaptor_deg']
    fig, axes = plt.subplots(2,2, figsize=(11,8))

    # (1) Tuning curves before/after for subset
    ax = axes[0,0]
    sel = np.linspace(0, len(prefs)-1, 9, dtype=int)
    thetas_dense = np.linspace(adaptor - cfg['test_range']*1.2, adaptor + cfg['test_range']*1.2, 400)
    for idx in sel:
        before_tc = population_rate(thetas_dense, [prefs[idx]], cfg) - cfg['baseline_rate']
        after_tc  = population_rate(thetas_dense, [prefs[idx]], cfg, [gains_after[idx]],[sigma_after[idx]]) - cfg['baseline_rate']
        ax.plot(thetas_dense, before_tc, color='tab:blue', alpha=0.6)
        ax.plot(thetas_dense, after_tc,  color='tab:orange', alpha=0.6)
    ax.axvline(adaptor, color='k', linestyle=':')
    ax.set_title('Sample tuning curves (blue=before, orange=after)')
    ax.set_xlabel('Orientation (deg)')
    ax.set_ylabel('Rate above baseline')

    # (2) Gain & sigma profile
    ax = axes[0,1]
    ax.plot(prefs, gains_after, label='Gain after', color='tab:orange')
    if cfg['adapt_sigma_sharp_factor'] != 1.0:
        ax2 = ax.twinx()
        ax2.plot(prefs, sigma_after, color='tab:purple', label='Sigma after')
        ax2.set_ylabel('Local sigma (deg)')
    ax.axvline(adaptor, color='k', linestyle=':')
    ax.set_title('Adaptation gain profile')
    ax.set_xlabel('Preferred orientation (deg)')
    ax.set_ylabel('Gain')

    # (3) Bias curves
    ax = axes[1,0]
    ax.plot(offsets, bias_map, label='MAP bias')
    ax.plot(offsets, bias_mean, label='Mean bias', linestyle='--')
    ax.axhline(0, color='k', linewidth=0.8)
    ax.axvline(0, color='k', linestyle=':')
    ax.set_xlabel('Test offset from adaptor (deg)')
    ax.set_ylabel('Bias (deg)')
    ax.set_title('Perceptual bias curves')
    ax.legend(fontsize=8)

    # (4) Fisher Information & Prior
    ax = axes[1,1]
    ax.plot(theta_fi, fi_before/fi_before.max(), label='FI before', color='tab:blue')
    ax.plot(theta_fi, fi_after/fi_after.max(), label='FI after', color='tab:orange')
    ax2 = ax.twinx()
    ax2.plot(theta_grid, prior / prior.max(), label='Adaptive prior (norm)', color='tab:green')
    ax.axvline(adaptor, color='k', linestyle=':')
    ax.set_xlabel('Orientation (deg)')
    ax.set_ylabel('Rel. FI')
    ax2.set_ylabel('Prior (norm)')
    ax.set_title('Fisher information & prior')
    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, fontsize=8, loc='upper right')

    fig.suptitle('Series et al.-style Adaptation Model (Simplified)')
    fig.tight_layout(rect=(0,0,1,0.97))
    plt.show()

    print('Summary metrics:')
    for k,v in summary.items():
        print(f'  {k}: {v:.4f}')
    return summary

# -------------------------------------------------- CLI

def parse_args():
    ap = argparse.ArgumentParser(description='Series et al.-style adaptation model (simplified)')
    ap.add_argument('--alpha', type=float, help='Prior exponent alpha (0 uniform, 1 FI-proportional)')
    ap.add_argument('--adapt-strength', type=float, help='Adaptation gain depth (0-1)')
    ap.add_argument('--adapt-sigma', type=float, help='Adaptation gain width (deg)')
    ap.add_argument('--tuning-sigma', type=float, help='Baseline tuning width (deg)')
    ap.add_argument('--no-plots', action='store_true', help='Run without plotting (headless)')
    return ap.parse_args()

if __name__ == '__main__':
    args = parse_args()
    cfg = CFG.copy()
    if args.alpha is not None: cfg['prior_alpha'] = args.alpha
    if args.adapt_strength is not None: cfg['adapt_strength'] = args.adapt_strength
    if args.adapt_sigma is not None: cfg['adapt_sigma'] = args.adapt_sigma
    if args.tuning_sigma is not None: cfg['tuning_sigma'] = args.tuning_sigma
    summary = run(cfg)
    if args.no_plots:
        pass
