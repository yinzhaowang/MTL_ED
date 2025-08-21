# Model specification for loading best_dselectk.pt
import pandas as pd
import numpy as np

def get_input_dim(test_data_path, col_list):
    df_test = pd.read_csv(test_data_path)
    raw_feats = df_test.loc[:, col_list]
    feat_df = raw_feats.select_dtypes(include=[np.number, bool])
    feat_df = feat_df.fillna(feat_df.mean())
    X_np = feat_df.to_numpy(dtype=float)
    return X_np.shape[1]

MODEL_SPECS = {
    'input_dim': None,  # will be set dynamically
    'hidden_dim': 256,
    'num_experts': 15,
    'num_tasks': 16,
    'k': 7,
    'temperature': 0.2
}
