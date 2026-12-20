from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 15

# sayısal kolonlar (medical_specialty frekansla kodlandığı için burada)
NUM = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "medical_specialty",
]
# sıralı kodlanmış kolonlar
ORDINAL = [
    "age", "gender", "change", "diabetesMed", "metformin", "glimepiride", "glipizide",
    "glyburide", "pioglitazone", "rosiglitazone", "insulin", "max_glu_serum", "A1Cresult",
]
# notebook 2'de one-hot yapılan kolonlar
ONEHOT = [
    "race", "admission_type_id", "diag_1_group", "diag_2_group", "diag_3_group",
    "payer_code", "discharge_disposition_id", "admission_source_id",
]
CAT = ORDINAL + ONEHOT
COLUMNS = CAT + NUM


def read(name):
    return pd.read_parquet(ROOT / "data" / "processed" / f"{name}.parquet")


# one-hot kolonları tekrar tek kolona topluyoruz, 104 kolon 30'a iniyor
def collapse(x):
    out = x[ORDINAL + NUM].copy()
    for c in ONEHOT:
        cols = [k for k in x.columns if k.startswith(c + "_")]
        out[c] = x[cols].to_numpy().argmax(axis=1)
    return out[COLUMNS].to_numpy(dtype=np.float32)


def load(name):
    return collapse(read(name))


def target(name):
    return read(name).squeeze().to_numpy()


# TabNet'e hangi kolonların kategorik olduğunu ve kaçar kategori olduğunu veriyoruz
def meta():
    X = load("X_train_sc")
    dims = (X[:, : len(CAT)].max(axis=0) + 1).astype(int).tolist()
    return dict(cat_idxs=list(range(len(CAT))), cat_dims=dims)


# eğitimden doğrulama ayırıyoruz, aynı hasta iki tarafa birden düşmüyor
def validation_data():
    frame, y = read("X_train_sc"), target("y_train_enc")
    df = pd.read_csv(ROOT / "data/processed/diabetes_cleaned.csv", usecols=["patient_nbr"])
    groups = df.patient_nbr.loc[frame.index].to_numpy()
    X = collapse(frame)
    folds = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    tr, va = next(folds.split(X, y, groups))
    return X[tr], y[tr], X[va], y[va], meta()
