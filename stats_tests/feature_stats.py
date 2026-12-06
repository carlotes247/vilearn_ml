# August 20, 2026 - Script for checking TE stats from Tobi's feature set for IUI 2026 paper submission
import pandas as pd
import os
import matplotlib.pyplot as plt

def plot_te_distribution(df: pd.DataFrame, save_to_disk: bool = False, output_dir: str = None):
    """Plot the distribution of TE window values before binarisation."""
    te_values = df['TE'].dropna()

    te_median = df['TE'].median()
    te_mean = df['TE'].mean()
    te_std = df['TE'].std()
    n = len(te_values)
    sem = te_std / (n ** 0.5)
    se_median = 1.253 * te_std / (n ** 0.5)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(te_values, bins=100, color='steelblue', edgecolor='black')
    ln_med = ax.axvline(te_median, color='green', linestyle='--')
    ln_mean = ax.axvline(te_mean, color='purple', linestyle='-.')
    ln_thr = ax.axvline(0.5, color='orange', linestyle=':')
    ax.set_title('TE Window Distribution')
    ax.set_xlabel('TE value')
    ax.set_ylabel('Count')

    # Legend with lines and summary stats
    ax.legend([ln_med, ln_mean, ln_thr],
              [f'Median = {te_median:.3f} (±{se_median:.4f})',
               f'Mean = {te_mean:.3f} (±{sem:.4f})',
               'Threshold = 0.5'])

    plt.tight_layout()

    if save_to_disk and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, 'te_distribution.png')
        plt.savefig(out_path, dpi=150)
        print(f"TE distribution plot saved to {out_path}")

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
