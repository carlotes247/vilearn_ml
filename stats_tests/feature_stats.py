# August 20, 2026 - Script for checking TE stats from Tobi's feature set for IUI 2026 paper submission
import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np

def plot_te_distribution(df: pd.DataFrame, save_to_disk: bool = False, output_dir: str = None):
    """Plot the distribution of TE window values before binarisation."""
    te_values = df['TE'].dropna()

    te_median = df['TE'].median()
    te_mean = df['TE'].mean()
    te_std = df['TE'].std()
    n = len(te_values)
    sem = te_std / (n ** 0.5)
    se_median = 1.253 * te_std / (n ** 0.5)

    plot_increments = 0.005 # this value seems nice to display, but we can use anything else

    # ---- Figure 1: Histogram ----
    fig_h, ax_h = plt.subplots(figsize=(8, 5))
    bin_edges_h = np.arange(0.0, 1.0, plot_increments)
    bin_edges_h = np.append(bin_edges_h, 1.0)
    ln_hist = ax_h.hist(te_values, bins=bin_edges_h, color='steelblue', edgecolor='black')
    ax_h.set_ylim(bottom=0)
    counts, bin_edges, _ = ln_hist
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    ln_med = ax_h.axvline(te_median, color='green', linestyle='--')
    med_count_high = np.sum(te_values >= te_median)
    med_count_low = np.sum(te_values < te_median)
    ln_mean = ax_h.axvline(te_mean, color='purple', linestyle='-.')
    mean_count_high = np.sum(te_values >= te_mean)
    mean_count_low = np.sum(te_values < te_mean)
    ln_thr = ax_h.axvline(0.5, color='orange', linestyle=':')
    thr_count_high = np.sum(te_values >= 0.5)
    thr_count_low = np.sum(te_values < 0.5)
    
    # Add text labels showing window counts near the top of each threshold line.
    # y is anchored just below the tallest bin (in count/data coords) and va='bottom'
    # places the text above that point so it sits high on the vertical lines.
    top_count = counts.max()
    ax_h.text(te_median + 0.001, top_count * 0.95, f'{med_count_high} High\n{med_count_low} Low', 
              ha='left', va='bottom', color='green', fontsize=9)
    ax_h.text(te_mean + 0.001, top_count * 0.95, f'{mean_count_high} High\n{mean_count_low} Low', 
              ha='left', va='bottom', color='purple', fontsize=9)
    ax_h.text(0.5 + 0.001, top_count * 0.95, f'{thr_count_high} High\n{thr_count_low} Low', 
              ha='left', va='bottom', color='orange', fontsize=9)
    
    # Set title and labels for histogram
    ax_h.set_title('TE Window Distribution — Histogram')
    ax_h.set_xlabel('TE value')
    ax_h.set_ylabel('Count')
    ln_total = plt.Line2D([0], [0], color='gray', label=f'Total windows = {n}')
    
    # Create legend with stats for the colored lines and total - position in upper left
    ax_h.legend([ln_med, ln_mean, ln_thr, ln_total],
               [f'Median = {te_median:.3f} (±{se_median:.4f})',
                f'Mean = {te_mean:.3f} (±{sem:.4f})',
                'Threshold = 0.5',
                f'Total windows = {n}'])
    plt.tight_layout()

    # ---- Figure 2: Scatter plot — windows grouped by TE value bins (x = bin center, y = window count) ----
    bin_edges = np.arange(0.0, 1.0, plot_increments)
    bin_edges = np.append(bin_edges, 1.0)  # append 1.0 to ensure upper bound is included
    bin_counts = np.histogram(te_values, bins=bin_edges)[0]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    # Assign each window to its 0.01-wide bin so its y value is that bin's window count
    bin_index = np.digitize(te_values, bin_edges, right=True) - 1
    bin_index = np.clip(bin_index, 0, len(bin_edges) - 2)
    window_bin_counts = bin_counts[bin_index]
    fig_s, ax_s = plt.subplots(figsize=(10, 4))
    ax_s.scatter(te_values, window_bin_counts, s=10, alpha=0.6, color='steelblue', edgecolor='black', zorder=3)
    ax_s.set_ylim(bottom=0)
    ax_s.axvline(te_median, color='green', linestyle='--', label=f'Median = {te_median:.3f}')
    ax_s.axvline(te_mean, color='purple', linestyle='-.', label=f'Mean = {te_mean:.3f}')
    ax_s.axvline(0.5, color='orange', linestyle=':', label='Threshold = 0.5')
    # Show the same high/low window counts on the scatter plot's threshold lines as the histogram
    top_count_s = window_bin_counts.max()
    ax_s.text(te_median + 0.001, top_count_s * 0.95, f'{med_count_high} High\n{med_count_low} Low',
              ha='left', va='bottom', color='green', fontsize=9)
    ax_s.text(te_mean + 0.001, top_count_s * 0.95, f'{mean_count_high} High\n{mean_count_low} Low',
              ha='left', va='bottom', color='purple', fontsize=9)
    ax_s.text(0.5 + 0.001, top_count_s * 0.95, f'{thr_count_high} High\n{thr_count_low} Low',
              ha='left', va='bottom', color='orange', fontsize=9)
    ax_s.set_title('TE Window Values — Scatter (x = TE value, y = bin window count)')
    ax_s.set_xlabel('TE value')
    ax_s.set_ylabel("Number of windows in that TE value's bin")
    # Tick at every 0.01 increment (rounded for readability) to show bin edges
    tick_positions = np.arange(0.0, 1.0 + plot_increments / 2, 0.01)
    ax_s.set_xticks(tick_positions)
    ax_s.set_xticklabels([f'{v:.2f}' for v in tick_positions], rotation=90, fontsize=6)
    ln_s_total = plt.Line2D([0], [0], color='gray')
    handles, labels = ax_s.get_legend_handles_labels()
    ax_s.legend(handles + [ln_s_total], labels + [f'Total windows = {n}'])
    plt.tight_layout()

    if save_to_disk and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fig_h_path = os.path.join(output_dir, 'te_histogram.png')
        fig_h.savefig(fig_h_path, dpi=150)
        print(f"TE histogram saved to {fig_h_path}")
        fig_s_path = os.path.join(output_dir, 'te_scatter.png')
        fig_s.savefig(fig_s_path, dpi=150)
        print(f"TE scatter plot saved to {fig_s_path}")

    plt.show()


def access_te_stats(df: pd.DataFrame):
    # Plot TE window distribution before binarisation
    plot_te_distribution(df, save_to_disk=False, output_dir='stats_tests/output')

    # Access the 'TE' column from the DataFrame
    te_column = df['TE']

    # Create a new column with binary values for TE (high or low)
    df['TE_binary_0.5_split'] = df['TE'].apply(lambda x: 'high' if x > 0.5 else 'low')
    df['TE_binary_median_split'] = df['TE'].apply(lambda x: 'high' if x > df['TE'].median() else 'low')
    df['TE_binary_mean_split'] = df['TE'].apply(lambda x: 'high' if x > df['TE'].mean() else 'low')

    # Describe the statistics of this column (mean, std, median, etc)
    print("Statistics for TE column:")
    print(df['TE'].describe())
    print_windows_stats(df, 'TE_binary_0.5_split', 'ALL')
    df_d_mask = df['group_type'] == 'dyad'
    df_d = df[df_d_mask]
    print_windows_stats(df_d, 'TE_binary_0.5_split', 'DYADS')
    df_t_mask = df['group_type'] == 'triad'
    df_t = df[df_t_mask]
    print_windows_stats(df_t, 'TE_binary_0.5_split', 'TRIADS')

    # print("---------------------------------")
    # print("Statistics for TE 0.5 split ALL discrete column:")
    # print(f"Total windows: {len(df['TE'])}")
    # print(df['TE_binary_0.5_split'].value_counts())
    # print(df['TE_binary_0.5_split'].value_counts() / len(df['TE']))    
    # print("---------------------------------")
    # print("Statistics for TE 0.5 split DYADS discrete column:")
    # df_d_mask = df['group_type'] == 'dyad'
    # df_d = df[df_d_mask]
    # print(df_d['TE_binary_0.5_split'].value_counts() / len(df_d))
    # # df_d = df.loc[df['TE'] & (df['group_type'] == 'dyad'), 'TE']
    # # print(df_d.value_counts() / len(df_d))    
    # print("---------------------------------")
    # print("Statistics for TE 0.5 split TRIADS discrete column:")
    # print(df['TE_binary_0.5_split'].value_counts() / len(df['TE']))    
    # print("---------------------------------")


    # print("Statistics for TE median split discrete column:")
    # print(df['TE_binary_median_split'].value_counts() / len(df['TE']))
    # print("---------------------------------")
    # print("Statistics for TE mean split discrete column:")
    # print(df['TE_binary_mean_split'].value_counts() / len(df['TE']))

def print_windows_stats(df: pd.DataFrame, col_name: str, group:str):
    print("---------------------------------")
    print(f"Statistics for TE {col_name} {group} discrete column:")
    print(f"Total windows: {len(df[col_name])}")
    print(df[col_name].value_counts())
    print(df[col_name].value_counts() / len(df['TE']))    
    print("---------------------------------")

    pass

if __name__ == "__main__":    
    # Example usage:
    csv_path = os.path.join(os.getcwd(), 'discover', 'paper_results', 'c2_features.csv')
    df = pd.read_csv(csv_path)
    access_te_stats(df)
    #print(te_stats.head())  # Print the first few rows of the TE stats
