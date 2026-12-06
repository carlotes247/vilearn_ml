# August 20, 2026 - Script for checking TE stats from Tobi's feature set for IUI 2026 paper submission
import pandas as pd
import os

def access_te_stats(df: pd.DataFrame):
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
