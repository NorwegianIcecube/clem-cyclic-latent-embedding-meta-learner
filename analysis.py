"""
CLEM — analysis and visualization of the hyperparameter sweep results.

Reads the per-run CSV produced by main.py (one row per CLEM training
run, plus per-anomaly JSON dumps with secondary-test-set results) and
produces all of the figures and tables reported in Chapter 4 of the
thesis:

    - Accuracy scaling vs. random chance              (§4.2 Fig. 4.1)
    - Per-condition relative-delta distributions      (§4.3 Fig. 4.2)
    - Positive-learning-rate heatmap                  (§4.3 Fig. 4.3)
    - Hidden-dim impact (boxplots + trend)            (§4.4.2 Fig. 4.4)
    - Sequence-length effect (sm * nc)                (§4.4.3 Fig. 4.5)
    - Joint (d, N) interaction heatmaps per sm        (§4.4.4 Fig. 4.6)
    - PCA biplot                                      (§4.4.4 Fig. 4.7)
    - Stability scatter                               (§4.4.4 Fig. 4.8)
    - Volcano plot of significance vs. relative delta (§4.5 Fig. 4.9)
    - Secondary-test-set replication scatter          (§4.6 Fig. 4.10)
    - Baseline-vs-gain floor/ceiling diagnostic       (§4.7 Fig. 4.11)
    - Per-condition significance CSV                  (Table 4.3)

The principal outcome metric is the relative delta
    rel_delta = (wl_acc - nl_acc) / nl_acc * 100
defined in §4.1 Equation 4.1. Statistical tests are paired t-tests on
the (nl, wl) pairs per condition (§4.5).
"""

import os
import re
import json
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Plot styling: consistent across all figures in Chapter 4.
sns.set_theme(style="whitegrid")
plt.rcParams.update({'figure.max_open_warning': 0})


def load_data():
    """
    Load the per-run results CSV and merge in secondary-test-set data
    from the per-anomaly JSON dumps.

    Handles legacy CSV files that use the older verbose column names
    (hidden_size, num_classes, ...) by renaming them to the short names
    used throughout this script and the thesis (hd, nc, sm, ...).

    Returns:
        df:     per-run DataFrame including the `relative_delta` column
                (§4.1 Eq. 4.1) and, where available, the merged-in
                secondary-test columns. Restricted to those nc values
                for which at least 20 runs are available, so the per-
                condition statistics use a consistent sample size.
        sec_df: the secondary-test-set DataFrame on its own (one row
                per flagged anomaly that produced a secondary test).
    """
    csv_path = "runs/experiment_results.csv"
    if not os.path.exists(csv_path):
        print(f"Error: Could not find {csv_path}")
        return None, None

    df = pd.read_csv(csv_path)

    # Map legacy long names to the short names used by this script and
    # in Chapter 4. New CSVs produced by main.py already use the short
    # names, so this rename is a no-op for them but a clean-up for any
    # older runs found on disk.
    rename_map = {
        'hidden_size': 'hd',
        'num_classes': 'nc',
        'seq_multiplier': 'sm',
        'run_idx': 'run',
        'no_learn_acc': 'nl_acc',
        'with_learn_acc': 'wl_acc',
        'delta_acc': 'delta'
    }
    df = df.rename(columns=rename_map)

    # Relative delta = (wl - nl) / nl * 100, the principal outcome metric
    # of Chapter 4 (Equation 4.1). The np.where guard handles the
    # degenerate case where nl_acc collapsed to 0 (cannot divide by 0).
    df['relative_delta'] = np.where(df['nl_acc'] > 0, (df['delta'] / df['nl_acc']) * 100, 0)

    # Restrict to nc values that have at least 20 completed runs, so the
    # per-condition statistics use a consistent sample size.
    completed_nc = df.groupby('nc')['run'].nunique()
    valid_ncs = completed_nc[completed_nc >= 20].index.tolist()

    if len(valid_ncs) == 0:
        print("Not enough complete data (20 runs) for any class size yet.")
    else:
        print(f"Loaded robust data for Class Counts (NC): {valid_ncs}")
        df = df[df['nc'].isin(valid_ncs)].copy()

    # Walk runs/anomalies/ and pull each anomaly's secondary-test result
    # out of its debug_info.json. Only runs that triggered an anomaly
    # ran the secondary test in main.py (§3.7).
    anomaly_dir = "runs/anomalies"
    sec_data_list = []

    if os.path.exists(anomaly_dir):
        dir_pattern = re.compile(r"run_(\d+)_.*_hd(\d+)_nc(\d+)_sm(\d+)")

        for folder in os.listdir(anomaly_dir):
            match = dir_pattern.match(folder)
            if match:
                run, hd, nc, sm = map(int, match.groups())
                json_path = os.path.join(anomaly_dir, folder, "debug_info.json")

                if os.path.exists(json_path):
                    with open(json_path, 'r') as f:
                        debug_info = json.load(f)
                        if "secondary_test" in debug_info.get("stats", {}):
                            sec_stats = debug_info["stats"]["secondary_test"]

                            sec_nl = sec_stats.get("nl_acc", 0)
                            sec_wl = sec_stats.get("wl_acc", 0)
                            sec_delta = sec_stats.get("delta", 0)
                            sec_rel_delta = (sec_delta / sec_nl * 100) if sec_nl > 0 else 0

                            sec_data_list.append({
                                "run": run, "hd": hd, "nc": nc, "sm": sm,
                                "sec_nl_acc": sec_nl,
                                "sec_wl_acc": sec_wl,
                                "sec_delta": sec_delta,
                                "sec_relative_delta": sec_rel_delta
                            })

    sec_df = pd.DataFrame(sec_data_list)
    if not sec_df.empty:
        df = pd.merge(df, sec_df, on=["run", "hd", "nc", "sm"], how="left")
        print(f"Merged Secondary Test Set data for {len(sec_df)} anomalous runs.")
    else:
        df["sec_nl_acc"] = np.nan
        df["sec_wl_acc"] = np.nan
        df["sec_delta"] = np.nan
        df["sec_relative_delta"] = np.nan
        print("No secondary test sets found in the anomalies folder yet.")

    return df, sec_df


def perform_pca(df, save_dir):
    """
    PCA biplot of (hd, nc, sm, relative_delta) after standardization.
    Reproduces Figure 4.7. PC1 captures the dominant nc <-> rel_delta
    co-variation (§4.4.4), PC2 captures sm.
    """
    print("\n" + "=" * 50)
    print("PRINCIPAL COMPONENT ANALYSIS (HYPERPARAMS -> RELATIVE DELTA)")
    print("=" * 50)

    features = ['hd', 'nc', 'sm', 'relative_delta']
    pca_df = df[features].dropna().copy()

    if len(pca_df) < 10:
        print("Not enough data for a stable PCA.")
        return

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(pca_df)

    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)

    pca_df['PC1'] = pca_result[:, 0]
    pca_df['PC2'] = pca_result[:, 1]

    exp_var = pca.explained_variance_ratio_
    print(f"Explained Variance: PC1 = {exp_var[0]*100:.1f}%, PC2 = {exp_var[1]*100:.1f}%")

    loadings = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=features)
    print("\nFeature Loadings (Higher magnitude means stronger pull on the component):")
    print(loadings.round(3))

    # Direct Spearman correlations to interpret the rotation in human-
    # readable terms (which hyperparams help / hurt the outcome).
    print("\nDirect Correlations with Relative Delta (Spearman):")
    corrs = pca_df.corr(method='spearman')['relative_delta'].drop('relative_delta')
    for feat, corr in corrs.items():
        print(f"  {feat:>2}: {corr:>6.3f} -> {'Boosts' if corr > 0 else 'Hurts'} relative performance.")

    plt.figure(figsize=(10, 8))

    # Scatter colored by relative delta so the spatial layout of the
    # cloud is interpretable at a glance.
    scatter = plt.scatter(pca_df['PC1'], pca_df['PC2'], c=pca_df['relative_delta'],
                          cmap='coolwarm', alpha=0.6, s=30)
    plt.colorbar(scatter, label='Relative Delta % ((WL-NL)/NL)')

    # Overlay the loading vectors so the reader can see which hyperparam
    # pulls in which direction relative to the cloud.
    for feature in features:
        x_val = loadings.loc[feature, 'PC1'] * max(pca_df['PC1'])
        y_val = loadings.loc[feature, 'PC2'] * max(pca_df['PC2'])

        plt.arrow(0, 0, x_val, y_val, color='black', alpha=0.8, width=0.02, head_width=0.15)
        plt.text(x_val * 1.15, y_val * 1.15, feature, color='black',
                 ha='center', va='center', fontweight='bold', fontsize=12)

    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.axvline(0, color='black', linestyle='--', alpha=0.3)
    plt.title(f"PCA Biplot: Hyperparameter Impact on Relative Delta\n"
              f"(PC1 & PC2 explain {sum(exp_var)*100:.1f}% of variance)")
    plt.xlabel(f"Principal Component 1 ({exp_var[0]*100:.1f}%)")
    plt.ylabel(f"Principal Component 2 ({exp_var[1]*100:.1f}%)")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/pca_biplot_relative_delta.png", dpi=300)
    plt.close()


def analyze_secondary_tests(df, save_dir):
    """
    Reproduce the secondary-test-set replication scatters (Figure 4.10 a
    and b). The key diagnostic from §4.6: only ~47% of positive-primary
    anomalies replicate as positive on a fresh class pool, indistinguish-
    able from the 50% chance rate.
    """
    sec_mask = df['sec_relative_delta'].notna()
    if not sec_mask.any():
        return

    print("\n" + "=" * 50)
    print("SECONDARY TEST SET ANALYSIS (ANOMALIES)")
    print("=" * 50)

    anomalies = df[sec_mask]

    # --- Panel a: all anomalies (primary vs secondary delta) -------------
    correlation = anomalies['relative_delta'].corr(anomalies['sec_relative_delta'])
    print(f"Global Correlation (All Anomalies): {correlation:.3f}")

    plt.figure(figsize=(8, 8))
    sns.scatterplot(data=anomalies, x='relative_delta', y='sec_relative_delta',
                    hue='nc', palette='viridis', s=100)

    min_val = min(anomalies['relative_delta'].min(), anomalies['sec_relative_delta'].min()) - 10
    max_val = max(anomalies['relative_delta'].max(), anomalies['sec_relative_delta'].max()) + 10
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Replication (y=x)')
    plt.axhline(0, color='black', linestyle='-', alpha=0.3)
    plt.axvline(0, color='black', linestyle='-', alpha=0.3)

    plt.title("Anomaly Replication: Primary vs Secondary Relative Delta")
    plt.xlabel("Primary Relative Delta %")
    plt.ylabel("Secondary Relative Delta % (Unseen Classes)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/secondary_test_all_anomalies.png", dpi=300)
    plt.close()

    # --- Panel b: positive primaries only, with generalization zone -------
    # The fraction of positive-primary runs that fall in the top-right
    # (both deltas positive) is the headline replication rate.
    pos_anomalies = anomalies[anomalies['relative_delta'] > 0].copy()

    if not pos_anomalies.empty:
        replicated_pos = pos_anomalies[pos_anomalies['sec_relative_delta'] > 0]
        rep_rate = (len(replicated_pos) / len(pos_anomalies)) * 100
        print(f"Positive Anomaly Replication: {len(replicated_pos)}/{len(pos_anomalies)} ({rep_rate:.1f}%)")

        plt.figure(figsize=(8, 8))
        sns.scatterplot(data=pos_anomalies, x='relative_delta', y='sec_relative_delta',
                        hue='nc', palette='viridis', s=120, edgecolor='black', alpha=0.8)

        limit = max(pos_anomalies['relative_delta'].max(), pos_anomalies['sec_relative_delta'].max()) + 10
        bottom = min(0, pos_anomalies['sec_relative_delta'].min()) - 10

        plt.plot([0, limit], [0, limit], 'r--', label='Perfect Replication (y=x)')
        plt.axhline(0, color='black', linestyle='-', alpha=0.5)
        plt.axvline(0, color='black', linestyle='-', alpha=0.5)

        # Top-right shaded region = generalization zone (positive primary
        # and positive secondary).
        plt.fill_between([0, limit], 0, limit, color='green', alpha=0.05, label='Generalization Zone')

        plt.title("Generalization Check: Positive Learning vs Unseen Classes")
        plt.xlabel("Primary Relative Delta % (Initial Success)")
        plt.ylabel("Secondary Relative Delta % (Generalization Success)")
        plt.xlim(-5, limit)
        plt.ylim(bottom, limit)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{save_dir}/secondary_test_positive_only_replication.png", dpi=300)
        plt.close()
        print(f"Generated positive-only replication plot for {len(pos_anomalies)} runs.")
    else:
        print("No positive learning anomalies found to analyze for generalization.")


def perform_statistical_tests(df):
    """
    Run a paired t-test (wl vs nl) per (nc, hd, sm) cell and compute
    Cohen's d for the absolute delta. The output table backs Figure 4.9
    (the volcano plot) and Table 4.3 (per-condition significance).

    Conditions with fewer than 5 runs are skipped, although in practice
    every cell in the reported grid has 20+ runs (§3.6.2).
    """
    results = []
    groups = df.groupby(['nc', 'hd', 'sm'])

    for (nc, hd, sm), group in groups:
        if len(group) < 5:
            continue

        nl_acc = group['nl_acc'].values
        wl_acc = group['wl_acc'].values
        rel_deltas = group['relative_delta'].values
        deltas = group['delta'].values

        # Paired t-test on (nl, wl) pairs, matching §4.5. SciPy's
        # ttest_rel handles the paired-difference computation internally.
        t_stat, p_val = stats.ttest_rel(wl_acc, nl_acc)

        # Cohen's d for the absolute delta — gives an effect-size measure
        # in standard-deviation units that is independent of n.
        mean_delta = np.mean(deltas)
        std_delta = np.std(deltas, ddof=1)
        cohens_d = (mean_delta / std_delta) if std_delta > 0 else 0.0

        mean_rel_delta = np.mean(rel_deltas)

        results.append({
            'Num_Classes (nc)': nc, 'Hidden_Dim (hd)': hd, 'Seq_Mult (sm)': sm,
            'Mean_NL': np.mean(nl_acc), 'Mean_WL': np.mean(wl_acc),
            'Mean_Abs_Delta': mean_delta, 'Mean_Relative_Delta': mean_rel_delta,
            'P-Value': p_val, 'Significant': p_val < 0.05, 'Effect_Size (Cohen d)': cohens_d
        })

    return pd.DataFrame(results)


def visualize_hidden_dim_impact(df, save_dir):
    """
    Reproduce the three latent-dimension-effect figures of §4.4.2:
    a boxplot (with and without outliers) of relative delta by hd and
    nc, and a per-nc trend line ±SEM on a log2 scale showing the
    non-monotonic peak near d=128 at higher nc.
    """
    print("\n" + "=" * 50)
    print("HIDDEN DIMENSION IMPACT ANALYSIS")
    print("=" * 50)

    # The "overall mean per hd" trend line connects the means computed
    # by pooling across all nc values, so the reader can see the broad
    # capacity trend across all class counts.
    hd_vals = sorted(df['hd'].unique())
    hd_means = [df[df['hd'] == v]['relative_delta'].mean() for v in hd_vals]

    # --- Boxplot with outliers -------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.boxplot(data=df, x='hd', y='relative_delta', hue='nc', palette='viridis', ax=ax)
    ax.axhline(0, color='red', linestyle='--', alpha=0.6)
    ax.plot(range(len(hd_vals)), hd_means, color='black', linestyle='--', linewidth=2,
            marker='D', markersize=8, markerfacecolor='white', markeredgewidth=2,
            label='Overall Mean', zorder=5)
    ax.set_title("Relative Learning Delta by Hidden Dimension Size & Class Count")
    ax.set_xlabel("Hidden Dimension Size (hd)")
    ax.set_ylabel("Relative Accuracy Delta % ((WL-NL)/NL)")
    ax.legend(title='Num Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/hd_impact_boxplot.png", dpi=300)
    plt.close()

    # --- Same boxplot, outliers hidden (legibility of box structure) -----
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.boxplot(data=df, x='hd', y='relative_delta', hue='nc', palette='viridis',
                showfliers=False, ax=ax)
    ax.axhline(0, color='red', linestyle='--', alpha=0.6)
    ax.plot(range(len(hd_vals)), hd_means, color='black', linestyle='--', linewidth=2,
            marker='D', markersize=8, markerfacecolor='white', markeredgewidth=2,
            label='Overall Mean', zorder=5)
    ax.set_title("Relative Learning Delta by Hidden Dimension Size & Class Count\n(outliers hidden)")
    ax.set_xlabel("Hidden Dimension Size (hd)")
    ax.set_ylabel("Relative Accuracy Delta % ((WL-NL)/NL)")
    ax.legend(title='Num Classes', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/hd_impact_boxplot_no_outliers.png", dpi=300)
    plt.close()

    # --- Trend plot: mean ±SEM vs hd on log2 axis ------------------------
    # Log2 because hd is sampled at {32, 64, 128, 256} — geometric spacing.
    agg = df.groupby(['hd', 'nc'])['relative_delta'].agg(['mean', 'sem']).reset_index()
    agg.columns = ['hd', 'nc', 'mean', 'sem']

    plt.figure(figsize=(10, 6))
    for nc_val in sorted(df['nc'].unique()):
        sub = agg[agg['nc'] == nc_val].sort_values('hd')
        plt.plot(sub['hd'], sub['mean'], marker='o', label=f'nc={nc_val}')
        plt.fill_between(sub['hd'], sub['mean'] - sub['sem'], sub['mean'] + sub['sem'], alpha=0.15)
    plt.axhline(0, color='red', linestyle='--', alpha=0.6)
    plt.xscale('log', base=2)
    plt.xticks(sorted(df['hd'].unique()), sorted(df['hd'].unique()))
    plt.title("Mean Relative Delta vs Hidden Dimension Size (±SEM, aggregated over sm)")
    plt.xlabel("Hidden Dimension Size (log₂ scale)")
    plt.ylabel("Mean Relative Accuracy Delta %")
    plt.legend(title='Num Classes')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/hd_impact_trend.png", dpi=300)
    plt.close()

    print("\nMean Relative Delta by Hidden Dim:")
    print(df.groupby('hd')['relative_delta'].agg(['mean', 'std', 'count']).round(3))


def visualize_interaction_heatmaps(df, save_dir):
    """
    Reproduce Figure 4.6 of §4.4.4: three side-by-side heatmaps of mean
    relative delta over (hd, nc), one panel per sm value, with a common
    color scale so the panels are directly comparable.
    """
    print("\n" + "=" * 50)
    print("INTERACTION HEATMAPS (HD × NC per SM)")
    print("=" * 50)

    sm_vals = sorted(df['sm'].unique())

    # Shared color scale from the 5th to 95th percentile across all data
    # so a few extreme outliers don't compress the visible range.
    vmin = df['relative_delta'].quantile(0.05)
    vmax = df['relative_delta'].quantile(0.95)

    fig, axes = plt.subplots(1, len(sm_vals), figsize=(6 * len(sm_vals), 5), sharey=True)
    if len(sm_vals) == 1:
        axes = [axes]

    for ax, sm_val in zip(axes, sm_vals):
        pivot = (df[df['sm'] == sm_val]
                 .groupby(['hd', 'nc'])['relative_delta']
                 .mean()
                 .unstack())
        sns.heatmap(pivot, ax=ax, cmap='coolwarm', center=0, vmin=vmin, vmax=vmax,
                    annot=True, fmt='.1f', linewidths=0.5)
        ax.set_title(f"SM = {sm_val}")
        ax.set_xlabel("Num Classes (nc)")
        ax.set_ylabel("Hidden Dim (hd)" if sm_val == sm_vals[0] else "")

    plt.suptitle("Mean Relative Delta % (hd × nc, per Sequence Multiplier)", y=1.02, fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/interaction_heatmap_hd_nc_per_sm.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved hd × nc interaction heatmap.")


def visualize_stability(df, save_dir):
    """
    Two stability-related figures: the mean-vs-std scatter (Fig. 4.8 in
    §4.4.4) showing that no condition is both reliably positive and low-
    variance, and the positive-learning-rate heatmap (Fig. 4.3 in §4.3)
    showing the fraction of runs per (hd, nc) cell with wl > nl.
    """
    print("\n" + "=" * 50)
    print("STABILITY & SUCCESS RATE ANALYSIS")
    print("=" * 50)

    stability = (df.groupby(['hd', 'nc', 'sm'])['relative_delta']
                 .agg(['std', 'mean'])
                 .reset_index())
    stability.columns = ['hd', 'nc', 'sm', 'std_delta', 'mean_delta']

    # Lower-right quadrant of this plot = reliable positive learning. The
    # empirical scatter has no points in that quadrant (§4.4.4).
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=stability, x='mean_delta', y='std_delta',
                    hue='hd', size='nc', sizes=(50, 300),
                    palette='viridis', alpha=0.85)
    plt.axvline(0, color='black', linestyle='--', alpha=0.3)
    plt.title("Mean vs Std of Relative Delta per Condition\n(lower-right = reliable positive learning)")
    plt.xlabel("Mean Relative Delta %")
    plt.ylabel("Std of Relative Delta % (run-to-run variance)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/stability_mean_vs_std.png", dpi=300)
    plt.close()

    # Fraction of runs with wl > nl, by (hd, nc), aggregated across sm.
    # A no-effect null would put every cell at 50%; the empirical heatmap
    # is in the 28%-62% band.
    pos_rate = (df.assign(positive=df['relative_delta'] > 0)
                .groupby(['hd', 'nc'])['positive']
                .mean()
                .unstack() * 100)

    plt.figure(figsize=(8, 5))
    sns.heatmap(pos_rate, annot=True, fmt='.0f', cmap='RdYlGn', vmin=0, vmax=100,
                linewidths=0.5, cbar_kws={'label': '% Runs with Positive Learning'})
    plt.title("Positive Learning Rate % (hd × nc, all sm pooled)")
    plt.xlabel("Num Classes (nc)")
    plt.ylabel("Hidden Dim (hd)")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/positive_learning_rate_heatmap.png", dpi=300)
    plt.close()
    print("Saved stability and positive-learning-rate plots.")


def visualize_sequence_length_effect(df, save_dir):
    """
    Reproduce Figure 4.5 of §4.4.3: mean relative delta vs the actual
    support sequence length T = sm * nc, one line per nc. The lines do
    not collapse at common T values, indicating that nc has effects on
    the learning signal beyond its contribution to T.
    """
    print("\n" + "=" * 50)
    print("ACTUAL SEQUENCE LENGTH EFFECT (sm × nc)")
    print("=" * 50)

    df = df.copy()
    df['seq_len'] = df['sm'] * df['nc']

    agg = (df.groupby(['seq_len', 'nc'])['relative_delta']
           .agg(['mean', 'sem'])
           .reset_index())
    agg.columns = ['seq_len', 'nc', 'mean', 'sem']

    plt.figure(figsize=(12, 6))
    for nc_val in sorted(df['nc'].unique()):
        sub = agg[agg['nc'] == nc_val].sort_values('seq_len')
        plt.plot(sub['seq_len'], sub['mean'], marker='o', label=f'nc={nc_val}')
        plt.fill_between(sub['seq_len'], sub['mean'] - sub['sem'],
                         sub['mean'] + sub['sem'], alpha=0.12)
    plt.axhline(0, color='red', linestyle='--', alpha=0.6)
    plt.title("Mean Relative Delta vs Actual Sequence Length (sm × nc)")
    plt.xlabel("Sequence Length (sm × nc)")
    plt.ylabel("Mean Relative Delta %")
    plt.legend(title='Num Classes')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/sequence_length_effect.png", dpi=300)
    plt.close()
    print("Saved sequence length effect plot.")


def visualize_baseline_vs_gain(df, save_dir):
    """
    Reproduce Figure 4.11 of §4.7: no-learn accuracy vs relative delta,
    one point per run, with a linear trend line. The negative Spearman
    correlation here is the floor/ceiling diagnostic discussed in §4.7.
    """
    print("\n" + "=" * 50)
    print("BASELINE ACCURACY vs LEARNING GAIN")
    print("=" * 50)

    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=df, x='nl_acc', y='relative_delta',
                    hue='nc', size='hd', sizes=(30, 180),
                    palette='viridis', alpha=0.65)
    # Linear trend overlay so the slope is visible alongside the cloud.
    z = np.polyfit(df['nl_acc'], df['relative_delta'], 1)
    x_line = np.linspace(df['nl_acc'].min(), df['nl_acc'].max(), 100)
    plt.plot(x_line, np.polyval(z, x_line), 'r--', alpha=0.7, label=f'Trend (slope={z[0]:.2f})')
    plt.axhline(0, color='black', linestyle='-', alpha=0.2)
    plt.title("No-Learn Baseline Accuracy vs Relative Learning Gain\n"
              "(tests for ceiling / floor effects)")
    plt.xlabel("No-Learn Accuracy % (NL)")
    plt.ylabel("Relative Delta % ((WL-NL)/NL)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/baseline_vs_relative_gain.png", dpi=300)
    plt.close()

    corr = df['nl_acc'].corr(df['relative_delta'], method='spearman')
    print(f"Spearman correlation (NL acc vs relative delta): {corr:.3f}")


def generate_visualizations(df, stats_df, save_dir):
    """
    Reproduce the remaining figures of Chapter 4 that aren't covered by
    the more specialized functions above:
        - Per-condition relative-delta boxplot (Fig. 4.2, panels a + b)
        - Accuracy scaling (Fig. 4.1, panels a + b)
        - Volcano plot of significance (Fig. 4.9)
    """
    print(f"\nGenerating standard plots and saving to {save_dir}/ ...")

    # --- Per-condition boxplots (Fig. 4.2 a + b) -------------------------
    # Two versions are generated: one with all outliers and one truncated
    # to the whisker range. The full version emphasizes the asymmetric
    # positive tail; the truncated version makes the box structure legible.
    nc_vals = sorted(df['nc'].unique())
    nc_means = [df[df['nc'] == v]['relative_delta'].mean() for v in nc_vals]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x='nc', y='relative_delta', hue='sm', palette='viridis', ax=ax)
    ax.axhline(0, color='red', linestyle='--', alpha=0.6)
    ax.plot(range(len(nc_vals)), nc_means, color='black', linestyle='--', linewidth=2,
            marker='D', markersize=8, markerfacecolor='white', markeredgewidth=2,
            label='Overall Mean', zorder=5)
    ax.set_title("Distribution of Relative Learning Deltas by Class Count & Sequence Multiplier")
    ax.set_xlabel("Number of Total Classes (nc)")
    ax.set_ylabel("Relative Accuracy Delta % ((WL-NL)/NL)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/relative_delta_distribution_by_nc_sm.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x='nc', y='relative_delta', hue='sm', palette='viridis',
                showfliers=False, ax=ax)
    ax.axhline(0, color='red', linestyle='--', alpha=0.6)
    ax.plot(range(len(nc_vals)), nc_means, color='black', linestyle='--', linewidth=2,
            marker='D', markersize=8, markerfacecolor='white', markeredgewidth=2,
            label='Overall Mean', zorder=5)
    ax.set_title("Distribution of Relative Learning Deltas by Class Count & Sequence Multiplier\n"
                 "(outliers hidden)")
    ax.set_xlabel("Number of Total Classes (nc)")
    ax.set_ylabel("Relative Accuracy Delta % ((WL-NL)/NL)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/relative_delta_distribution_by_nc_sm_no_outliers.png", dpi=300)
    plt.close()

    # --- Accuracy scaling (Fig. 4.1 a + b) -------------------------------
    # Absolute version and chance-normalized version. The normalized
    # version makes the no-learn-at-chance finding visually unambiguous
    # by collapsing the random-guess curve to a flat line at 1.0.
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='nc', y='nl_acc', marker='o', label='No-Learn Baseline')
    sns.lineplot(data=df, x='nc', y='wl_acc', marker='X', label='With-Learn')

    ncs = sorted(df['nc'].unique())
    expected_random = [100.0 / (nc - (nc // 2)) for nc in ncs]
    sns.lineplot(x=ncs, y=expected_random, color='red', linestyle=':', label='Random Guessing')

    plt.title("Accuracy Scaling as Problem Complexity Increases")
    plt.xlabel("Total Classes (nc)")
    plt.ylabel("Accuracy %")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/accuracy_scaling_trend.png", dpi=300)
    plt.close()

    # Normalize each accuracy by (nc/2)/100 so random chance becomes 1.0
    # at every nc and the lines are directly comparable across class
    # counts (§4.2 panel b).
    df_norm = df.copy()
    df_norm['nl_acc_norm'] = df_norm['nl_acc'] * (df_norm['nc'] / 2) / 100
    df_norm['wl_acc_norm'] = df_norm['wl_acc'] * (df_norm['nc'] / 2) / 100

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_norm, x='nc', y='nl_acc_norm', marker='o', label='No-Learn Baseline')
    sns.lineplot(data=df_norm, x='nc', y='wl_acc_norm', marker='X', label='With-Learn')
    plt.axhline(1.0, color='red', linestyle=':', alpha=0.9, label='Random Guessing (= 1.0×)')

    plt.title("Normalized Accuracy Scaling (× Random-Chance Baseline)\n"
              "Values > 1.0 = better than random")
    plt.xlabel("Total Classes (nc)")
    plt.ylabel("Accuracy / Random Baseline (×)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/accuracy_scaling_trend_normalized.png", dpi=300)
    plt.close()

    # --- Volcano plot (Fig. 4.9) -----------------------------------------
    # The y-axis is inverted log-scale so visually higher = more
    # significant. Point size encodes Cohen's d so effect sizes are
    # readable alongside p-values, addressing the limitation that with
    # n=20 per condition the per-cell p-value can miss real effects that
    # the effect size would catch.
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=stats_df, x='Mean_Relative_Delta', y='P-Value', hue='Significant',
                    size='Effect_Size (Cohen d)', sizes=(20, 200),
                    palette={True: 'green', False: 'gray'})
    plt.axhline(0.05, color='red', linestyle='--', alpha=0.6)
    plt.axvline(0, color='black', linestyle='-', alpha=0.3)
    plt.yscale('log')
    plt.gca().invert_yaxis()
    plt.title("Volcano Plot: Significance vs Mean Relative Delta")
    plt.xlabel("Mean Relative Accuracy Delta %")
    plt.ylabel("P-Value (Log Scale)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/volcano_significance_relative_plot.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    df, sec_df = load_data()

    if df is not None and not df.empty:
        save_dir = "runs/analysis"
        os.makedirs(save_dir, exist_ok=True)

        # The order of these calls is not load-bearing; each function
        # writes its own subset of the Chapter 4 figures to save_dir.
        perform_pca(df, save_dir)
        analyze_secondary_tests(df, save_dir)

        stats_df = perform_statistical_tests(df)
        generate_visualizations(df, stats_df, save_dir)

        visualize_hidden_dim_impact(df, save_dir)
        visualize_interaction_heatmaps(df, save_dir)
        visualize_stability(df, save_dir)
        visualize_sequence_length_effect(df, save_dir)
        visualize_baseline_vs_gain(df, save_dir)

        # Per-condition significance CSV used as Table 4.3 in the report.
        stats_df.to_csv(os.path.join(save_dir, "statistical_significance_report.csv"), index=False)
        print("\nAnalysis complete! View the graphs in the runs/analysis/ folder.")
    else:
        print("No data loaded; nothing to analyze.")
