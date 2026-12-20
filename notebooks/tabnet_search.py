import json

import numpy as np
import optuna
import torch
from joblib import Parallel, delayed
from pytorch_tabnet.metrics import Metric
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.metrics import f1_score, recall_score
from tabnet_data import ROOT, SEED

OUT = ROOT / "reports" / "tabnet_optuna"


# en iyi turu seçerken makro F1'e bakıyoruz
class MacroF1(Metric):
    def __init__(self):
        self._name, self._maximize = "macro_f1", True

    def __call__(self, y, p):
        return f1_score(y, p.argmax(1), average="macro")


# modeli kurup eğiten kısım
def fit(params, X, y, meta, valid=None, epochs=100):
    torch.set_num_threads(1)
    model = TabNetClassifier(
        **meta,
        cat_emb_dim=2,
        n_d=params["width"],
        n_a=params["width"],
        n_steps=params["steps"],
        gamma=params["gamma"],
        lambda_sparse=1e-4,
        optimizer_params={"lr": params["lr"]},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        seed=SEED,
        device_name="cpu",
        verbose=0,
    )
    # az görülen sınıfa daha çok ağırlık veriyoruz
    w = torch.tensor((len(y) / np.bincount(y)) ** params["alpha"], dtype=torch.float32)
    evaluation = (
        dict(eval_set=[valid], eval_name=["valid"], eval_metric=["logloss", MacroF1]) if valid else {}
    )
    model.fit(
        X,
        y,
        weights=0,
        loss_fn=torch.nn.CrossEntropyLoss(weight=w),
        max_epochs=epochs,
        patience=12 if valid else 0,
        batch_size=1024,
        virtual_batch_size=256,
        drop_last=False,
        compute_importance=valid is None,
        **evaluation,
    )
    return model


# tek bir denemenin doğrulama skoru
def evaluate_trial(params, data):
    X, y, V, v, meta = data
    model = fit(params, X, y, meta, (V, v))
    pred = model.predict(V)
    score = f1_score(v, pred, average="macro")
    return score, model.best_epoch + 1, recall_score(v == 2, pred == 2), model.history.history


# denenecek ayarların aralıkları
def suggest(t):
    return dict(
        width=t.suggest_categorical("width", [8, 12, 16]),
        steps=t.suggest_int("steps", 2, 4),
        gamma=t.suggest_float("gamma", 1.2, 1.8, step=0.1),
        lr=t.suggest_float("lr", 0.008, 0.035, log=True),
        alpha=t.suggest_float("alpha", 0.60, 1.0, step=0.05),
    )


# 20 deneme yapıp en iyisini kaydediyoruz
def search(data):
    OUT.mkdir(parents=True, exist_ok=True)
    sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8, constant_liar=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(dict(width=8, steps=3, gamma=1.5, lr=0.02, alpha=0.75))
    history = {}
    # denemeler dörderli gruplar halinde aynı anda çalışıyor
    with Parallel(n_jobs=4) as run:
        for group in range(5):
            trials = [study.ask() for _ in range(4)]
            results = run(delayed(evaluate_trial)(suggest(t), data) for t in trials)
            for t, (score, epochs, recall, h) in zip(trials, results):
                t.set_user_attr("epochs", int(epochs))
                t.set_user_attr("recall_30", float(recall))
                study.tell(t, score)
                history[t.number] = h
            study.trials_dataframe().to_csv(OUT / "trials.csv", index=False)
            (OUT / "history.json").write_text(json.dumps(history, default=float))
            print(
                f"{4 * (group + 1)}/20 bitti, en iyi makro F1: {study.best_value:.4f}", flush=True
            )
    best = study.best_trial
    result = dict(trial=best.number, params=best.params, valid_macro_f1=best.value, **best.user_attrs)
    (OUT / "best.json").write_text(json.dumps(result, indent=2))
    return result
