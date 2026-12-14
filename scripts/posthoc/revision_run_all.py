#!/usr/bin/env python3
"""Task 0 (post hoc): re-run the experiments and save per-window predictions with class probabilities.
usage (from stealth_scan_testbed_work): python3 scripts/revision/run_all.py REEXTRACT_DIR PART
PART: indist:<features> | cross | cross_tuned | batchC | external | lc | lc_norm14 | nested_xgb | w120_indist | w120_cross | w120_batchC
Each part writes results/revision/parts/<PART>.csv.gz. The split, feature and model code is copied from train.py,
eval_batchC.py, tune.py, learning_curve.py and eval_external.py; check_repro.py compares the results with the published files.
All models are trained here only; the analysis scripts never train."""
import os, sys, itertools, warnings
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xgb_cpu import xgb_fit_proba
warnings.filterwarnings("ignore")

XDIR, PART = sys.argv[1], sys.argv[2]
OUT = "results/revision/parts/%s.csv.gz" % PART.replace(":", "_")
CLASSES = ["CONNECT", "DECOY", "FIN", "NORMAL", "NULL", "SYN", "XMAS"]
SCANS_TIMED = ["SYN", "FIN", "NULL", "XMAS", "DECOY"]
COLL = ("main", "extra", "hard", "hard_b")
RAT = ["syn", "fin", "rst", "ack", "psh", "urg", "n_null", "n_xmas", "n_fin_only", "n_syn_only", "n_sports"]
META = ("label", "timing", "group", "src", "w", "window_id")
rd = lambda f: pd.read_csv(f, keep_default_na=False, na_values=[""])


def load(names, W):
    """Frozen feature files at 30 s (re-extraction gives only the src and window-index columns); re-extracted files otherwise."""
    out = []
    for n in names:
        x = rd(f"{XDIR}/{n}_W{W}.csv")
        if W == 30:
            d = rd(f"data/{n}_W30.csv")
            assert len(d) == len(x) and (d.group.values == x.group.values).all() and (d.n_pkts.values == x.n_pkts.values).all()
            d["src"], d["w"] = x.src.values, x.w.values
        else:
            d = x
        d["window_id"] = [f"{n}_W{W}:{i}" for i in range(len(d))]
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    g = d.group.astype(str)
    refused = d.timing.astype(str).str.startswith("CR")
    d["benign_type"] = np.where(~d.label.isin(["NORMAL", "BUSY"]), "",
                                np.where(refused, "refused", np.where(g.str.startswith("BUSY_H"), "busy_h",
                                         np.where(g.str.startswith("BUSY"), "busy", "normal"))))
    if "batch_c" in names:      # batch C mixed benign sessions are of the BUSY_H type
        d.loc[(d.benign_type != "") & ~refused, "benign_type"] = "busy_h"
    d["label"] = d.label.replace({"BUSY": "NORMAL"})
    d["ports"] = pd.to_numeric(g.str.extract(r"_n(\d+)r\d+$")[0])
    return d


def features(d, kind):
    base = [c for c in d.columns if c not in META + ("benign_type", "ports", "cls", "tool") and not c.startswith("rep_")]
    allc = [c for c in d.columns if c not in META + ("benign_type", "ports", "cls", "tool")]
    if kind == "count19": f = d[base]
    elif kind == "all22": f = d[allc]
    elif kind == "no_src": f = d[[c for c in base if c != "n_src_concurrent"]]
    else:
        f = pd.DataFrame({"r_" + c: d[c] / d["n_pkts"] for c in RAT})
        for c in ("ports_per_pkt", "avg_pkt_size", "n_src_concurrent"): f[c] = d[c]
    assert f.shape[1] == {"count19": 19, "all22": 22, "no_src": 18, "norm14": 14}[kind], (kind, list(f.columns))
    return np.log1p(f.clip(lower=0).values.astype("float32"))


def rules(d):               # identical to rules.py / eval_batchC.py
    n = d.n_pkts; f = lambda c: d[c] / n
    return np.select([d.n_src_concurrent > 3, f("n_null") > 0.5, f("n_xmas") > 0.5, f("n_fin_only") > 0.5, f("ack") > 0.5,
                      (f("syn") > 0.5) & (f("n_sports") > 0.5) & (d.avg_pkt_size > 66), f("syn") > 0.5],
                     ["DECOY", "NULL", "XMAS", "FIN", "NORMAL", "CONNECT", "SYN"], default="NORMAL")


def keras_proba(attn, Xtr, idx, sw, Xte, seed, ncls, cfg=(32, 64, 64, 0.2)):
    import tensorflow as tf
    from tensorflow.keras import layers as L
    tf.keras.utils.set_random_seed(seed)
    f1, f2, u, dr = cfg
    i = L.Input((Xtr.shape[1], 1))
    x = L.Conv1D(f1, 3, padding="same", activation="relu")(i); x = L.BatchNormalization()(x); x = L.Dropout(dr)(x)
    x = L.Conv1D(f2, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
    x = L.Bidirectional(L.LSTM(u, return_sequences=True))(x)
    if attn:
        a = L.MultiHeadAttention(num_heads=2, key_dim=16)(x, x); x = L.LayerNormalization()(x + a); x = L.GlobalAveragePooling1D()(x)
    else:
        x = L.Bidirectional(L.LSTM(u // 2))(x)
    x = L.Dense(64, activation="relu")(x); x = L.Dropout(dr)(x)
    m = tf.keras.Model(i, L.Dense(ncls, activation="softmax")(x)); m.compile("adam", "sparse_categorical_crossentropy")
    m.fit(Xtr[..., None], idx, sample_weight=sw, epochs=30, batch_size=64, verbose=0)
    return m.predict(Xte[..., None], verbose=0)


def fit_proba(name, Xtr, ytr, Xte, seed, cfg=None):
    """returns (classes, probability matrix); default settings unless cfg is given (tune.py's format)"""
    classes, idx = np.unique(ytr, return_inverse=True)
    sw = compute_sample_weight("balanced", ytr)
    if name == "XGBoost":
        return classes, xgb_fit_proba(Xtr, idx, sw, Xte, seed, len(classes), **(cfg or {}))
    if name == "DT":
        kw = {} if cfg is None else dict(max_depth=cfg["d"], min_samples_leaf=cfg["l"])
        m = DecisionTreeClassifier(random_state=seed, **kw).fit(Xtr, ytr, sample_weight=sw)
    elif name == "RF":
        kw = {} if cfg is None else dict(max_depth=cfg["d"], min_samples_leaf=cfg["l"], max_features=cfg["mf"])
        m = RandomForestClassifier(300, random_state=seed, n_jobs=-1, **kw).fit(Xtr, ytr, sample_weight=sw)
    elif name in ("MLP", "MLP-balanced"):
        m = MLPClassifier(cfg["h"] if cfg else (128, 64), alpha=cfg["a"] if cfg else 1e-4, max_iter=300, random_state=seed)
        m = m.fit(Xtr, ytr, sample_weight=sw) if name == "MLP-balanced" else m.fit(Xtr, ytr)
    else:
        kw = {} if cfg is None else dict(cfg=cfg["c"])
        return classes, keras_proba(name.endswith("Attn"), Xtr, idx, sw, Xte, seed, len(classes), **kw)
    return m.classes_, m.predict_proba(Xte)


rows = []
COLS = ["experiment", "regime", "features", "model", "seed", "fold", "window_id", "group", "label", "timing", "ports",
        "benign_type", "src", "w", "n_pkts", "pred"] + ["p_" + c for c in CLASSES]


def keep(test, exp, regime, feats, model, seed, fold, pred=None, classes=None, proba=None):
    d = test[["window_id", "group", "label", "timing", "ports", "benign_type", "src", "w", "n_pkts"]].copy()
    if proba is not None:
        pred = np.asarray(classes)[proba.argmax(1)]
        for c in CLASSES:
            j = np.where(np.asarray(classes) == c)[0]
            d["p_" + c] = np.round(proba[:, j[0]], 5) if len(j) else 0.0
    d["experiment"], d["regime"], d["features"], d["model"], d["seed"], d["fold"] = exp, regime, feats, model, seed, fold
    d["pred"] = np.asarray(pred).astype(str)
    rows.append(d.reindex(columns=COLS))


def save():
    pd.concat(rows).to_csv(OUT, index=False)


def run_split(d, X, tr, te, exp, regime, feats, models, seed, fold):
    sc = StandardScaler().fit(X[tr]); A, B = sc.transform(X[tr]), sc.transform(X[te])
    y = d.label.values.astype(str)
    for m in models:
        c, p = fit_proba(m, A, y[tr], B, seed)
        keep(d.iloc[te], exp, regime, feats, m, seed, fold, classes=c, proba=p)
        print("done", exp, regime, feats, m, seed, fold, flush=True)


def cross_split(d, seed):
    y = d.label.values.astype(str); groups = d.group.values; timing = d.timing.astype(str).values
    timed = np.isin(y, SCANS_TIMED)
    rng = np.random.RandomState(seed); ug = np.unique(groups[~timed]); rng.shuffle(ug); gtr = set(ug[: len(ug) // 2])
    in_tr = np.where(timed, np.isin(timing, ["T3", "T4"]), np.isin(groups, list(gtr)))
    return np.where(in_tr)[0], np.where(~in_tr)[0]


ALL6 = ["DT", "RF", "XGBoost", "MLP", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]
ALL7 = ["DT", "RF", "XGBoost", "MLP", "MLP-balanced", "CNN-BiLSTM", "CNN-BiLSTM-Attn"]


def do_indist(W, exp, kinds):
    d = load(COLL, W); y = d.label.values.astype(str)
    for kind in kinds:
        X = features(d, kind)
        for seed in (0, 1, 2):
            for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, d.group.values)):
                if kind == kinds[0]:
                    keep(d.iloc[te], exp, "cv", "-", "rules", seed, fold, pred=rules(d.iloc[te]))
                run_split(d, X, tr, te, exp, "cv", kind, ALL6, seed, fold)
            save()


def do_cross(W, exp):
    d = load(COLL, W)
    for seed in (0, 1, 2):
        tr, te = cross_split(d, seed)
        keep(d.iloc[te], exp, "T3+T4", "-", "rules", seed, 0, pred=rules(d.iloc[te]))
        for kind in ("count19", "norm14"):
            run_split(d, features(d, kind), tr, te, exp, "T3+T4", kind, ALL7, seed, 0)
        save()


def do_batchC(W, exp):
    train = load(COLL, W); test = load(("batch_c",), W)
    assert not set(train.group) & set(test.group)
    keep(test, exp, "none", "-", "rules", 0, 0, pred=rules(test))
    timed = train.label.isin(SCANS_TIMED)
    REG = {"T3+T4": ((~timed) | train.timing.isin(["T3", "T4"])).values, "all_earlier": np.ones(len(train), bool)}
    y = train.label.values.astype(str)
    for kind in ("count19", "norm14"):
        Xa, Xb = features(train, kind), features(test, kind)
        for regime, mask in REG.items():
            sc = StandardScaler().fit(Xa[mask]); A, B = sc.transform(Xa[mask]), sc.transform(Xb)
            for m in ALL7:
                for seed in (0, 1, 2):
                    c, p = fit_proba(m, A, y[mask], B, seed)
                    keep(test, exp, regime, kind, m, seed, 0, classes=c, proba=p)
                print("done", exp, regime, kind, m, flush=True)
            save()


XGB_GRID = [dict(max_leaves=nl, n_estimators=ne, learning_rate=lr) for nl in (15, 31) for ne in (200, 500) for lr in (0.05, 0.1)]


def select_xgb(X, y, g, seed):
    """as tune.py: inner grouped 3-fold CV on the training part, macro-F1"""
    best, bs = None, -1
    for cfg in XGB_GRID:
        s_ = []
        for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, g):
            s = StandardScaler().fit(X[a])
            c, p = fit_proba("XGBoost", s.transform(X[a]), y[a], s.transform(X[b]), seed, cfg)
            s_.append(f1_score(y[b], c[p.argmax(1)], labels=np.unique(y[b]), average="macro", zero_division=0))
        if np.mean(s_) > bs: best, bs = cfg, float(np.mean(s_))
    return best, bs


if PART.startswith("indist:"):
    do_indist(30, "in_dist", [PART.split(":")[1]])
elif PART == "cross":
    do_cross(30, "cross")
elif PART in ("cross_tuned", "nested_xgb"):
    d = load(COLL, 30); X = features(d, "count19"); y = d.label.values.astype(str); cfgs = []
    saved = rd("results/res_tuned_v3_cross.csv")
    if PART == "cross_tuned":                    # published configurations are re-used; only XGBoost is selected here
        for seed in (0, 1, 2):
            tr, te = cross_split(d, seed); sc = StandardScaler().fit(X[tr]); A, B = sc.transform(X[tr]), sc.transform(X[te])
            for m in ALL6:
                if m == "XGBoost":
                    cfg, cv = select_xgb(X[tr], y[tr], d.group.values[tr], seed)
                else:
                    cfg = eval(saved[(saved.model == m) & (saved.seed == seed)].cfg.iloc[0]); cv = np.nan
                cfgs.append(dict(model=m, seed=seed, cfg=str(cfg), inner_cv=cv))
                c, p = fit_proba(m, A, y[tr], B, seed, cfg)
                keep(d.iloc[te], "cross_tuned", "T3+T4", "count19", m, seed, 0, classes=c, proba=p)
                print("done", PART, m, seed, cfg, flush=True)
            save(); pd.DataFrame(cfgs).to_csv("results/revision/cfg_cross_tuned.csv", index=False)
    else:
        for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, d.group.values)):
            cfg, cv = select_xgb(X[tr], y[tr], d.group.values[tr], 0)
            cfgs.append(dict(model="XGBoost", fold=fold, cfg=str(cfg), inner_cv=cv))
            sc = StandardScaler().fit(X[tr]); c, p = fit_proba("XGBoost", sc.transform(X[tr]), y[tr], sc.transform(X[te]), 0, cfg)
            keep(d.iloc[te], "in_dist_nested", "cv", "count19", "XGBoost", 0, fold, classes=c, proba=p)
            print("done", PART, fold, cfg, flush=True)
            save(); pd.DataFrame(cfgs).to_csv("results/revision/cfg_nested_xgb.csv", index=False)
elif PART == "batchC":
    do_batchC(30, "batchC")
elif PART == "external":                         # XGBoost only (added after freezing); the frozen predictions are re-used
    train = load(COLL, 30); bc = load(("batch_c",), 30)
    x = rd("data/ext_W30.csv")
    x["window_id"] = [f"ext_W30:{i}" for i in range(len(x))]; x["w"] = np.nan; x["ports"] = np.nan; x["benign_type"] = ""
    TAB = {"SYN": (140, 150, 160), "CONNECT": (142, 152), "NULL": (143, 153, 162), "XMAS": (144, 154, 163),
           "FIN": (145, 156, 164), "OOV_ACK": (146, 157, 165), "OOV_WINDOW": (147,), "OOV_MAIMON": (148,), "OOV_FULLXMAS": (155,)}
    by = {f"192.168.181.{n}": c for c, ns in TAB.items() for n in ns}
    x["label"] = [by.get(s, "UNLABELLED") for s in x.src]
    timed = train.label.isin(SCANS_TIMED)
    T = {"T3+T4": train[(~timed) | train.timing.isin(["T3", "T4"])], "all_earlier": train,
         "all_own": pd.concat([train, bc], ignore_index=True)}
    for kind in ("count19", "norm14"):
        for regime, tr in T.items():
            Xa = features(tr, kind); Xb = features(x.drop(columns=["window_id", "w", "ports", "benign_type"]), kind)
            sc = StandardScaler().fit(Xa); A, B = sc.transform(Xa), sc.transform(Xb)
            for seed in (0, 1, 2):
                c, p = fit_proba("XGBoost", A, tr.label.values.astype(str), B, seed)
                keep(x, "external", regime, kind, "XGBoost", seed, 0, classes=c, proba=p)
    frozen = rd("results/res_ext_pred.csv")
    for key, f in frozen.groupby(["method", "features", "train", "seed"], sort=False):
        assert len(f) == len(x) and (f.src.values == x.src.values).all() and (f.n_pkts.values == x.n_pkts.values).all()
        kind = {"scalefree14": "norm14"}.get(key[1], key[1])
        keep(x, "external", key[2], kind, key[0], key[3], 0, pred=f.pred.values)
    save()
elif PART in ("lc", "lc_norm14"):                # learning curve, XGBoost only (DT, RF, MLP are published)
    from joblib import Parallel, delayed
    kind = "norm14" if PART == "lc_norm14" else "count19"
    lcfile = "results/revision/lc_xgboost%s.csv" % ("_norm14" if kind == "norm14" else "")
    d = load(COLL, 30); X = features(d, kind); y = d.label.values.astype(str)
    timing = d.timing.astype(str).values; groups = d.group.values; timed = np.isin(y, SCANS_TIMED)
    POOL = ["T1", "T2", "T5", "T6", "T7", "T8", "T9"]
    summary = []
    for seed in (0, 1, 2):
        rng = np.random.RandomState(seed); ug = np.unique(groups[~timed]); rng.shuffle(ug); neg = np.isin(groups, ug[: len(ug) // 2])
        for target in POOL:
            te_s = np.where(timed & (timing == target))[0]; te_n = np.where(~timed & ~neg & (y == "NORMAL"))[0]
            te = np.concatenate([te_s, te_n])
            for k in range(len(POOL)):
                for S in itertools.combinations([p for p in POOL if p != target], k):
                    tr = np.where(np.where(timed, np.isin(timing, ["T3", "T4"] + list(S)), neg))[0]
                    sc = StandardScaler().fit(X[tr])
                    c, p = fit_proba("XGBoost", sc.transform(X[tr]), y[tr], sc.transform(X[te]), seed)
                    pred = c[p.argmax(1)]; ps, pn = pred[:len(te_s)], pred[len(te_s):]
                    summary.append(dict(model="XGBoost", seed=seed, target=target, k=k, train_extra="+".join(S) or "-",
                                        n_test_scan=len(te_s), recall=float((ps == y[te_s]).mean()),
                                        detected=float((ps != "NORMAL").mean()), fpr_normal=float((pn != "NORMAL").mean())))
                    keep(d.iloc[te], "lc", f"target={target};extra={'+'.join(S) or '-'}", kind, "XGBoost", seed, 0, classes=c, proba=p)
            print("done lc", seed, target, flush=True)
            pd.DataFrame(summary).to_csv(lcfile, index=False)
    save()
elif PART == "w120_indist":
    do_indist(120, "w120_in_dist", ["count19", "norm14"])
elif PART == "w120_cross":
    do_cross(120, "w120_cross")
elif PART == "w120_batchC":
    do_batchC(120, "w120_batchC")
else:
    raise SystemExit("unknown part")
print("DONE", PART, flush=True)
