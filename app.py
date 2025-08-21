import dash
from dash import html, dcc, Output, Input, dash_table
import os
import torch
import pandas as pd
import numpy as np
import importlib.util

# Path to model and test data
MODEL_PATH = os.path.join("assets", "best_dselectk.pt")
TEST_DATA_PATH = os.path.join("..", "data", "test_with_outcomes.csv")

# List of input features and outcomes
col_list = [
    "age", "gender", "n_ed_30d", "n_ed_90d", "n_ed_365d", "n_hosp_30d", "n_hosp_90d", 
    "n_hosp_365d", "n_icu_30d", "n_icu_90d", "n_icu_365d", "triage_temperature", "triage_heartrate", 
    "triage_resprate", "triage_o2sat", "triage_sbp", "triage_dbp", "triage_pain", "triage_acuity",
    "chiefcom_chest_pain", "chiefcom_abdominal_pain", "chiefcom_headache", "chiefcom_shortness_of_breath", 
    "chiefcom_back_pain", "chiefcom_cough", "chiefcom_nausea_vomiting", "chiefcom_fever_chills", 
    "chiefcom_syncope", "chiefcom_dizziness", "cci_MI", "cci_CHF", "cci_PVD", "cci_Stroke", "cci_Dementia", 
    "cci_Pulmonary", "cci_Rheumatic", "cci_PUD", "cci_Liver1", "cci_DM1", "cci_DM2", "cci_Paralysis", 
    "cci_Renal", "cci_Cancer1", "cci_Liver2", "cci_Cancer2", "cci_HIV", "eci_Arrhythmia", "eci_Valvular", 
    "eci_PHTN",  "eci_HTN1", "eci_HTN2", "eci_NeuroOther", "eci_Hypothyroid", "eci_Lymphoma", 
    "eci_Coagulopathy", "eci_Obesity", "eci_WeightLoss", "eci_FluidsLytes", "eci_BloodLoss", "eci_Anemia", 
    "eci_Alcohol", "eci_Drugs","eci_Psychoses", "eci_Depression"
]
outcome_list = [
    "outcome_hospitalization", "outcome_critical", "outcome_ed_revisit_3d", "outcome_sepsis", 
    "outcome_pneumonia_bacterial", "outcome_pneumonia_viral", "outcome_pneumonia_all", "outcome_ards", 
    "outcome_pe", "outcome_copd_exac", "outcome_asthma_acute_exac", "outcome_copd_asthma", "outcome_ahf", 
    "outcome_acs_mi", "outcome_stroke", "outcome_aki"
]

# Import model and spec from assets
spec = importlib.util.spec_from_file_location("dselectk_model", os.path.join("assets", "dselectk_model.py"))
dselectk_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dselectk_model)

spec2 = importlib.util.spec_from_file_location("dselectk_model_spec", os.path.join("assets", "dselectk_model_spec.py"))
dselectk_model_spec = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(dselectk_model_spec)

MODEL_SPECS = dselectk_model_spec.MODEL_SPECS
get_input_dim = dselectk_model_spec.get_input_dim

MODEL_SPECS['input_dim'] = get_input_dim(TEST_DATA_PATH, col_list)

def load_model():
    model = dselectk_model.DSelectKModel(**dselectk_model_spec.MODEL_SPECS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model

def get_one_test_row(row_index=None):
    if row_index is None or row_index < 0:
        row_index = 0
    df = pd.read_csv(TEST_DATA_PATH, usecols=col_list+outcome_list, skiprows=range(1, row_index+1), nrows=1)
    feat_df = df.loc[:, col_list].select_dtypes(include=[np.number, bool])
    feat_df = feat_df.fillna(feat_df.mean())
    X_np = feat_df.to_numpy(dtype=float)
    return torch.from_numpy(X_np).float()

def predict_one_row(model, x):
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).numpy().flatten()
    return probs

app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1('Dselect_k Model Dashboard'),
    html.P('Probabilities for each task (select a test row):'),
    dcc.Input(id='row-index', type='number', min=0, step=1, placeholder='Row #', style={'marginRight': '10px'}),
    html.Button('Predict', id='predict-btn', n_clicks=0),
    html.Div(id='running-msg', style={'marginTop': '10px', 'color': 'blue'}),
    html.Div(id='prob-table')
])

from dash.dependencies import State

@app.callback(
    [Output('prob-table', 'children'), Output('running-msg', 'children')],
    [Input('predict-btn', 'n_clicks')],
    [State('row-index', 'value')]
)
def update_prob_table(n_clicks, row_index):
    import time
    if n_clicks == 0:
        table_data = [{"Task": name, "Probability": ""} for name in outcome_list]
        return dash_table.DataTable(
            columns=[{"name": i, "id": i} for i in ["Task", "Probability"]],
            data=table_data,
            style_cell={'textAlign': 'left', 'padding': '5px'},
            style_header={'fontWeight': 'bold'},
            style_table={'width': '50%'}
        ), ''
    # Show running message
    running_msg = 'Model is running...'
    table_data = [{"Task": name, "Probability": ""} for name in outcome_list]
    # Show empty table and running message while processing
    # (Dash will update again after this callback finishes)
    # time.sleep(1)  # Optionally simulate delay
    model = load_model()
    x = get_one_test_row(row_index)
    probs = predict_one_row(model, x)
    table_data = [{"Task": name, "Probability": f"{prob:.4f}"} for name, prob in zip(outcome_list, probs)]
    return dash_table.DataTable(
        columns=[{"name": i, "id": i} for i in ["Task", "Probability"]],
        data=table_data,
        style_cell={'textAlign': 'left', 'padding': '5px'},
        style_header={'fontWeight': 'bold'},
        style_table={'width': '50%'}
    ), ''

if __name__ == '__main__':
    app.run(debug=True)
