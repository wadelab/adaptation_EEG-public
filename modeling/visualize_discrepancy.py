#!/usr/bin/env python3
"""
Visual comparison of static vs dynamic adaptation mechanisms.
"""

import sys
sys.path.append('.')
from series_contrast_adaptation_model import *
import matplotlib.pyplot as plt

def create_discrepancy_figure():
    """Create a figure showing the adaptation discrepancy."""
    
    cfg = Config()
    cfg.plot = False
    c50_base = generate_population(cfg)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Test contrasts
    test_contrasts = np.linspace(0.1, 0.9, 20)
    
    # 1. Static adaptation ratios across contrasts
    ax = axes[0, 0]
    static_ratios = []
    for c in test_contrasts:
        cfg_static = Config(**cfg.__dict__)
        cfg_static.adaptor = c
        cfg_static.probe = c
        c50_adapted, gains = apply_adaptation(c50_base, cfg_static)
        eeg_before = eeg_proxy(c, c50_base, cfg.exponent, cfg.rmax)
        eeg_after = np.sum(c * slope(c, c50_adapted, cfg.exponent, cfg.rmax) * gains)
        static_ratios.append(eeg_after / eeg_before)
    
    ax.plot(test_contrasts, static_ratios, 'o-', label='Static model', color='blue')
    ax.axhline(1, color='gray', linestyle=':', alpha=0.7)
    ax.axvline(0.4, color='red', linestyle='--', alpha=0.7, label='Current adaptor')
    ax.axvline(0.8, color='orange', linestyle='--', alpha=0.7, label='Secondary adaptor')
    ax.set_xlabel('Adaptation/Probe Contrast')
    ax.set_ylabel('EEG Ratio (after/before)')
    ax.set_title('Static Adaptation: EEG Response')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Dynamic adaptation ratios across contrasts
    ax = axes[0, 1]
    dynamic_ratios = [final_dynamic_eeg_ratio(c, c50_base, cfg) for c in test_contrasts]
    
    ax.plot(test_contrasts, dynamic_ratios, 's-', label='Dynamic model', color='green')
    ax.axhline(1, color='gray', linestyle=':', alpha=0.7)
    ax.axvline(0.4, color='red', linestyle='--', alpha=0.7, label='Current adaptor')
    ax.axvline(0.8, color='orange', linestyle='--', alpha=0.7, label='Secondary adaptor')
    ax.set_xlabel('Stimulus Contrast')
    ax.set_ylabel('EEG Ratio (final/initial)')
    ax.set_title('Dynamic Adaptation: EEG Response')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Direct comparison
    ax = axes[1, 0]
    ax.plot(test_contrasts, static_ratios, 'o-', label='Static model', color='blue', linewidth=2)
    ax.plot(test_contrasts, dynamic_ratios, 's-', label='Dynamic model', color='green', linewidth=2)
    ax.axhline(1, color='gray', linestyle=':', alpha=0.7)
    ax.axvline(0.4, color='red', linestyle='--', alpha=0.7)
    ax.axvline(0.8, color='orange', linestyle='--', alpha=0.7)
    ax.set_xlabel('Contrast')
    ax.set_ylabel('EEG Ratio')
    ax.set_title('Static vs Dynamic: Direct Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Mechanism breakdown for 80% contrast
    ax = axes[1, 1]
    contrast_80 = 0.8
    
    # Static model breakdown
    cfg_static = Config(**cfg.__dict__)
    cfg_static.adaptor = contrast_80
    
    # No adaptation
    eeg_baseline = eeg_proxy(contrast_80, c50_base, cfg.exponent, cfg.rmax)
    
    # Only gain reduction
    c50_ret = retune_c50(c50_base, cfg_static)
    gains_only = compute_gains(c50_base, cfg_static)
    eeg_gains_only = np.sum(contrast_80 * slope(contrast_80, c50_base, cfg.exponent, cfg.rmax) * gains_only)
    
    # Gains + retuning
    eeg_gains_retune = np.sum(contrast_80 * slope(contrast_80, c50_ret, cfg.exponent, cfg.rmax) * gains_only)
    
    # Full static model (with slope preservation)
    c50_adapted, gains_full = apply_adaptation(c50_base, cfg_static)
    eeg_full_static = np.sum(contrast_80 * slope(contrast_80, c50_adapted, cfg.exponent, cfg.rmax) * gains_full)
    
    # Dynamic model
    eeg_dynamic = final_dynamic_eeg_ratio(contrast_80, c50_base, cfg) * eeg_baseline
    
    # Bar plot
    labels = ['Baseline', 'Gains only', 'Gains+Retune', 'Full Static', 'Dynamic']
    values = [eeg_baseline, eeg_gains_only, eeg_gains_retune, eeg_full_static, eeg_dynamic]
    ratios = [v/eeg_baseline for v in values]
    
    bars = ax.bar(range(len(labels)), ratios, 
                  color=['gray', 'lightblue', 'blue', 'darkblue', 'green'])
    ax.axhline(1, color='black', linestyle='-', alpha=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_ylabel('EEG Ratio')
    ax.set_title('Mechanism Breakdown at 80% Contrast')
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, ratio) in enumerate(zip(bars, ratios)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{ratio:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.suptitle('EEG Adaptation Discrepancy: Static vs Dynamic Models', fontsize=16, y=1.02)
    plt.show()

if __name__ == "__main__":
    create_discrepancy_figure()
