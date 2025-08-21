import torch
import pandas as pd
import numpy as np
from assets.dselectk_model import DSelectKModel
from assets.dselectk_model_spec import MODEL_SPECS, get_input_dim

# Path to model and test data
MODEL_PATH = 'assets/best_dselectk.pt'
TEST_DATA_PATH = '../data/test_with_outcomes.csv'

# List of input features and outcomes (update as needed)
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

# Dynamically set input_dim
MODEL_SPECS['input_dim'] = get_input_dim(TEST_DATA_PATH, col_list)

def load_model():
    model = DSelectKModel(**MODEL_SPECS)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    model.eval()
    return model

def get_one_test_row():
    # Read only the first row for demonstration
    df = pd.read_csv(TEST_DATA_PATH, usecols=col_list+outcome_list, nrows=1)
    feat_df = df.loc[:, col_list].select_dtypes(include=[np.number, bool])
    feat_df = feat_df.fillna(feat_df.mean())
    X_np = feat_df.to_numpy(dtype=float)
    return torch.from_numpy(X_np).float()

def predict_one_row(model, x):
    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits).numpy().flatten()
    return probs

def main():
    model = load_model()
    x = get_one_test_row()
    probs = predict_one_row(model, x)
    print("Probabilities for each task:")
    for name, prob in zip(outcome_list, probs):
        print(f"{name}: {prob:.4f}")

if __name__ == "__main__":
    main()
