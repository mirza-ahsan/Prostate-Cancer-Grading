"""Hyperparameter tuning of a head, kept honest by a held-out fold.

The cross-site protocols test on every slide of the other hospital, so settings
chosen by cross-site scores would be judged on slides the tuning saw. Instead,
fold HOLDOUT_FOLD (4) is kept out of tuning altogether:

1. Tuning uses folds 0 to 3 only: train on TUNE_TRAIN_FOLDS (0, 1, 2), score on
   TUNE_VALID_FOLD (3). The objective is the mean QWK over OBJECTIVE_PROTOCOLS
   (mixed, and each hospital to the other within those folds), each the mean
   over TUNE_SEEDS (0, 1), because one cross-site score moves by about 0.02
   between seeds.
2. Optuna's TPE sampler (seeded by the number of trials already stored, so a
   resumed study does not repeat itself) proposes settings from search_space; the first
   trial is always DEFAULTS, the fixed settings used so far, so the study shows
   what they score on the same split. A trial whose running mean after a
   protocol is below the median of earlier trials at that point is stopped
   (MedianPruner). The study is stored in SQLite, so a crash or shutdown keeps
   finished trials and tune resumes.
3. The comparison that counts (holdout_predictions): train on folds 0 to 3,
   test on fold 4, under EVAL_PROTOCOLS (the three above and Radboud only),
   five seeds each, for the tuned and the default settings alike.

Settings tuned: learning rate, weight decay, dropout, epochs, the soft-label
sigma and the model's widths (for the RoPE head also heads and MLP ratio). The
loss is soft labels, decided in notebook 17.
"""

import functools
import os

import numpy as np
import optuna

from src.mil import (
    SEEDS,
    GatedABMIL,
    TileTransformerABMIL,
    fit_abmil,
    predict_abmil,
    qwk,
)

TUNE_TRAIN_FOLDS = (0, 1, 2)
TUNE_VALID_FOLD = 3
HOLDOUT_FOLD = 4
HOLDOUT_TRAIN_FOLDS = (0, 1, 2, 3)
TUNE_SEEDS = (0, 1)
OBJECTIVE_PROTOCOLS = ("mixed", "radboud_to_karolinska", "karolinska_to_radboud")
EVAL_PROTOCOLS = (*OBJECTIVE_PROTOCOLS, "radboud_only")
LOSS = "soft_labels"
HEADS_NEED_POSITIONS = {"abmil": False, "roformer": True}

DEFAULTS = {
    "abmil": {"lr": 1e-4, "weight_decay": 1e-5, "dropout": 0.25, "epochs": 20, "sigma": 1.0,
              "hidden": 512, "attention": 256},
    "roformer": {"lr": 1e-4, "weight_decay": 1e-5, "dropout": 0.25, "epochs": 20, "sigma": 1.0,
                 "hidden": 512, "attention": 256, "heads": 8, "mlp_ratio": 4},
}


def search_space(trial, head):
    """Propose one set of settings for a head; every DEFAULTS value lies inside the space."""
    params = {
        "lr": trial.suggest_float("lr", 3e-5, 1e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "epochs": trial.suggest_int("epochs", 10, 40, step=5),
        "sigma": trial.suggest_float("sigma", 0.5, 2.0),
    }
    if head == "abmil":
        params["hidden"] = trial.suggest_categorical("hidden", [256, 512, 1024])
        params["attention"] = trial.suggest_categorical("attention", [128, 256, 512])
    else:
        params["hidden"] = trial.suggest_categorical("hidden", [256, 512])
        params["attention"] = trial.suggest_categorical("attention", [128, 256])
        params["heads"] = trial.suggest_categorical("heads", [4, 8])
        params["mlp_ratio"] = trial.suggest_categorical("mlp_ratio", [2, 4])
    return params


def model_builder(head, params):
    """The model-building function for fit_abmil, with the given widths and dropout."""
    if head == "abmil":
        return functools.partial(GatedABMIL, hidden=params["hidden"], attention=params["attention"],
                                 dropout=params["dropout"])
    return functools.partial(TileTransformerABMIL, rope=True, hidden=params["hidden"],
                             attention=params["attention"], dropout=params["dropout"], heads=params["heads"],
                             mlp_ratio=params["mlp_ratio"])


def split_ids(labels, train_folds, test_fold, protocol):
    """Training and test slide IDs for a protocol, using only the given folds.

    mixed: every slide of the training folds, every slide of the test fold.
    radboud_to_karolinska / karolinska_to_radboud: one hospital's slides of the
    training folds, the other hospital's slides of the test fold.
    radboud_only: Radboud slides on both sides.
    """
    train = labels["fold"].isin(train_folds)
    test = labels["fold"] == test_fold
    hospital = {"radboud_to_karolinska": ("radboud", "karolinska"),
                "karolinska_to_radboud": ("karolinska", "radboud"),
                "radboud_only": ("radboud", "radboud")}.get(protocol)
    if hospital:
        train &= labels["provider"] == hospital[0]
        test &= labels["provider"] == hospital[1]
    elif protocol != "mixed":
        raise ValueError(f"unknown protocol {protocol!r}")
    return labels.index[train].tolist(), labels.index[test].tolist()


def run(bags, labels, positions, head, params, train_folds, test_fold, protocol, seeds):
    """Train one model per seed with the given settings; return (test IDs, predictions [seeds, test])."""
    train_ids, test_ids = split_ids(labels, train_folds, test_fold, protocol)
    grades = labels.loc[train_ids, "isup_grade"].to_numpy()
    model_fn = model_builder(head, params)
    pos = positions if HEADS_NEED_POSITIONS[head] else None
    predictions = []
    for seed in seeds:
        model = fit_abmil(bags, train_ids, grades, seed=seed, epochs=params["epochs"], model_fn=model_fn,
                          positions=pos, loss=LOSS, lr=params["lr"], weight_decay=params["weight_decay"],
                          sigma=params["sigma"])
        predictions.append(predict_abmil(model, bags, test_ids, positions=pos, loss=LOSS))
    return test_ids, np.stack(predictions)


def tune(head, bags, labels, positions, n_trials, storage_path, log=print):
    """Run (or resume) the study for a head until it has n_trials finished trials; return the study.

    1. Open the SQLite study, creating it if needed; a new study's first trial
       is DEFAULTS[head].
    2. Each trial: settings from search_space; for each objective protocol in
       turn, train TUNE_SEEDS models on the tuning folds and score fold 3; report
       the running mean, and stop the trial if the pruner says so.
    3. The objective is the mean QWK over the protocols.
    """
    os.makedirs(os.path.dirname(storage_path), exist_ok=True)
    study = optuna.create_study(study_name=head, storage=f"sqlite:///{storage_path}", load_if_exists=True,
                                direction="maximize",
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
    # Seed the sampler with the number of trials already stored: a resumed study
    # would otherwise restart the same random sequence and repeat earlier settings.
    study.sampler = optuna.samplers.TPESampler(seed=len(study.trials))
    if not study.trials:
        study.enqueue_trial(DEFAULTS[head])

    def objective(trial):
        params = search_space(trial, head)
        scores = []
        for step, protocol in enumerate(OBJECTIVE_PROTOCOLS):
            test_ids, predictions = run(bags, labels, positions, head, params, TUNE_TRAIN_FOLDS, TUNE_VALID_FOLD,
                                        protocol, TUNE_SEEDS)
            truth = labels.loc[test_ids, "isup_grade"].to_numpy()
            scores.append(float(np.mean([qwk(truth, p) for p in predictions])))
            trial.set_user_attr(protocol, scores[-1])
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                log(f"trial {trial.number} pruned after {protocol}: {np.round(scores, 4).tolist()}")
                raise optuna.TrialPruned()
        log(f"trial {trial.number}: {np.mean(scores):.4f} {np.round(scores, 4).tolist()} {params}")
        return float(np.mean(scores))

    done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for t in study.trials)
    if done < n_trials:
        study.optimize(objective, n_trials=n_trials - done, catch=())
    return study


def holdout_predictions(bags, labels, positions, head, params, seeds=SEEDS):
    """Train on folds 0-3 and predict fold 4 under every EVAL_PROTOCOLS, one model per seed.

    Returns {protocol: (test IDs, predictions [seeds, test])}. Fold 4 was never
    seen by the tuning, so tuned and default settings compare honestly here.
    """
    return {protocol: run(bags, labels, positions, head, params, HOLDOUT_TRAIN_FOLDS, HOLDOUT_FOLD, protocol, seeds)
            for protocol in EVAL_PROTOCOLS}
