#!/usr/bin/env python3
"""Pipeline de régression multi-sorties : rebalance sur l’humidité, features
dérivées, ensemble de cinq estimateurs à base d’arbres (trois forêts aléatoires,
deux extra-trees), entraînés sur tout le jeu d’apprentissage rebalancé,
moyenne des prédictions sur le jeu test, export tabulaire des concentrations."""
from __future__ import annotations

import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# Répertoire contenant ce fichier ; sert de base pour chemins relatifs.
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_data_dir() -> Path:
    """Retourne le chemin absolu du répertoire ``data`` contenant les CSV d’entrée.

    Teste successivement : parent de ce fichier, parent du parent, répertoire
    courant, parent du répertoire courant ; chaque candidat est le répertoire
    ``data`` attendu sous ces bases.

    Returns:
        Répertoire où est présent le fichier ``x_train_T9QMMVq.csv``.

    Raises:
        FileNotFoundError: si aucun candidat ne convient.
    """
    print("[étape] Recherche du dossier data/ (x_train_T9QMMVq.csv)…")
    candidates = [SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd(), Path.cwd().parent]
    for base in candidates:
        d = base / "data"
        ok = (d / "x_train_T9QMMVq.csv").is_file()
        print(f"  essai : {d} → {'trouvé' if ok else 'non'}")
        if ok:
            return d.resolve()
    raise FileNotFoundError(
        "x_train_T9QMMVq.csv introuvable dans un sous-répertoire « data » des emplacements testés."
    )


# Noms des colonnes capteurs (entrées) et des 23 cibles de concentration.
FEATURE_COLS = [
    "Humidity", "M12", "M13", "M14", "M15",
    "M4", "M5", "M6", "M7", "R", "S1", "S2", "S3",
]
TARGET_COLS = [f"c{i:02d}" for i in range(1, 24)]

# Cinq membres : 3 RF (profondeur max 20) + 2 Extra-Trees (profondeur illimitée).
# Tuple : (type, n_arbres, max_depth, min_samples_leaf, graine).
ENSEMBLE = [
    ("RF", 300, 20, 2, 42),
    ("RF", 300, 20, 2, 123),
    ("RF", 300, 20, 2, 456),
    ("ET", 300, None, 2, 42),
    ("ET", 300, None, 2, 123),
]


def balance_humidity(dfX: pd.DataFrame, dfY: pd.DataFrame, dftest: pd.DataFrame):
    """Rééquilibre la part d’échantillons « secs » dans le train pour coller au test.

    Si le train contient proportionnellement plus de lignes avec Humidity ≤ 0.173
    que le jeu test, on sous-échantillonne aléatoirement (graine fixe) ces lignes
    sèches pour n’en garder qu’autant que dans le test, tout en conservant toutes
    les lignes Humidity > 0.1 (zone de chevauchement avec le seuil sec).

    Args:
        dfX: Capteurs train (sans ID), alignés avec ``dfY``.
        dfY: Cibles train (c01…c23), même nombre de lignes que ``dfX``.
        dftest: Capteurs test (sans ID), utilisé seulement pour compter les « secs ».

    Returns:
        Tuple ``(dfX_rebalancé, dfY_rebalancé)``, index réinitialisés.
    """
    print("[étape] Rebalance humidité (alignement train ↔ test, seuil sec 0.173)…")
    dry = 0.173
    dfX = dfX.reset_index(drop=True)
    dfY = dfY.reset_index(drop=True)
    n_test = int((dftest["Humidity"] <= dry).sum())
    n_train = int((dfX["Humidity"] <= dry).sum())
    n_before = len(dfX)
    print(f"  lignes train avant : {n_before} | secs train : {n_train} | secs test : {n_test}")

    if n_train > n_test:
        rng = np.random.RandomState(42)
        h0 = dfX[dfX["Humidity"] <= dry].index
        wet = dfX[dfX["Humidity"] > 0.1].index
        keep_dry = pd.Index(rng.choice(h0, size=n_test, replace=False))
        keep = pd.Index(np.concatenate([keep_dry.to_numpy(), wet.to_numpy()]))
        keep = keep[rng.permutation(len(keep))]
        dfX = dfX.loc[keep].reset_index(drop=True)
        dfY = dfY.loc[keep].reset_index(drop=True)
        print(f"  sous-échantillonnage des secs appliqué → {len(dfX)} lignes")
    else:
        print("  pas de sous-échantillonnage (déjà cohérent avec le test)")

    print(f"  lignes train après : {len(dfX)}")
    return dfX, dfY


def prepare_features(df: pd.DataFrame, split_label: str) -> pd.DataFrame:
    """Construit les features dérivées à partir des capteurs bruts.

    Blocs : transformations polynomiales (√, log1p, carré) sur chaque capteur sauf
    Humidity ; ratios et différences entre capteurs consécutifs ; agrégats (mean,
    std, min, max) sur les familles M* et S* ; ratio R/Humidity ; interactions binaires
    prédéfinies (S×M, R×S, R×M).

    Args:
        df: DataFrame contenant au moins les colonnes présentes dans ``FEATURE_COLS``.
        split_label: Libellé uniquement pour les logs et les barres tqdm (ex. "train" / "test").

    Returns:
        DataFrame avec colonnes de base + features calculées, sans doublons de noms.
    """
    print(f"[étape] Feature engineering ({split_label})…")
    avail = [c for c in FEATURE_COLS if c in df.columns]
    base = df[avail].copy().reset_index(drop=True)
    ex: dict[str, pd.Series] = {}

    for col in tqdm(avail[1:], desc=f"  [{split_label}] polynomiales (√, log, x²)", leave=False):
        ex[f"{col}_sq"] = base[col] ** 2
        ex[f"{col}_sqrt"] = np.sqrt(np.abs(base[col]))
        ex[f"{col}_log"] = np.log1p(np.abs(base[col]))

    sensors = avail[1:]
    for i in tqdm(range(len(sensors) - 1), desc=f"  [{split_label}] ratios & diffs", leave=False):
        a, b = sensors[i], sensors[i + 1]
        ex[f"{a}_{b}_ratio"] = base[a] / base[b].replace(0, 1e-9)
        ex[f"{a}_{b}_diff"] = base[a] - base[b]

    print(f"  [{split_label}] statistiques de groupe (M*, S*)…")
    m_cols = [c for c in ["M4", "M5", "M6", "M7", "M12", "M13", "M14", "M15"] if c in base]
    s_cols = [c for c in ["S1", "S2", "S3"] if c in base]
    if m_cols:
        ex["M_mean"] = base[m_cols].mean(axis=1)
        ex["M_std"] = base[m_cols].std(axis=1)
        ex["M_max"] = base[m_cols].max(axis=1)
        ex["M_min"] = base[m_cols].min(axis=1)
    if s_cols:
        ex["S_mean"] = base[s_cols].mean(axis=1)
        ex["S_std"] = base[s_cols].std(axis=1)
    if m_cols and s_cols:
        ex["M_S_diff"] = base[m_cols].mean(axis=1) - base[s_cols].mean(axis=1)
    if "R" in base.columns and "Humidity" in base.columns:
        ex["R_Humidity_ratio"] = base["R"] / base["Humidity"].replace(0, 1e-9)

    pairs = [("S1", "M4"), ("S2", "M5"), ("S3", "M6"), ("R", "S1"), ("R", "M4")]
    for a, b in tqdm([p for p in pairs if p[0] in base.columns and p[1] in base.columns],
                    desc=f"  [{split_label}] interactions croisées", leave=False):
        ex[f"{a}_x_{b}"] = base[a] * base[b]

    out = pd.concat([base, pd.DataFrame(ex, index=base.index)], axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    print(f"  [{split_label}] → {out.shape[1]} colonnes, {out.shape[0]} lignes")
    return out


def make_estimator(kind: str, n_est: int, depth, leaf: int, seed: int):
    """Instancie un ``RandomForestRegressor`` ou un ``ExtraTreesRegressor``.

    Configuration partagée : ``max_features='sqrt'``, ``min_samples_split=5``,
    ``n_jobs=6`` pour la construction parallèle des arbres.

    Args:
        kind: ``"RF"`` ou ``"ET"`` (ExtraTrees : tirage aléatoire des coupes).
        n_est: Nombre d’estimateurs (arbres) dans la forêt.
        depth: Profondeur max des arbres ; ``None`` = pas de limite (Extra Trees).
        leaf: ``min_samples_leaf``.
        seed: Graine pour reproductibilité.

    Returns:
        Estimateur scikit-learn prêt à être enveloppé dans ``MultiOutputRegressor``.
    """
    cfg = dict(
        n_estimators=n_est,
        max_depth=depth,
        min_samples_split=5,
        min_samples_leaf=leaf,
        max_features="sqrt",
        n_jobs=6,
        random_state=seed,
    )
    return RandomForestRegressor(**cfg) if kind == "RF" else ExtraTreesRegressor(**cfg)


def main():
    """Enchaîne chargement, rebalance, features, entraînement des cinq membres,
    agrégation par moyenne, puis écriture d’un CSV de soumission (ID + c01…c23).

    Affiche des messages par étape et des barres de progression ``tqdm``.
    """
    t0 = time.time()
    print("\n========== RF — démarrage ==========\n")

    data = resolve_data_dir()

    print("\n[étape] Chargement des fichiers CSV…")
    paths = {
        "x_train": data / "x_train_T9QMMVq.csv",
        "y_train": data / "y_train_R0MqWmu.csv",
        "x_test": data / "x_test_9F13O5s.csv",
    }
    frames: dict[str, pd.DataFrame] = {}
    for name, path in tqdm(paths.items(), desc="  lecture disque", unit="fichier"):
        print(f"  lecture {name} : {path.name} …")
        frames[name] = pd.read_csv(path)
        print(f"    → shape {frames[name].shape}")

    x_train = frames["x_train"]
    y_train = frames["y_train"]
    x_test = frames["x_test"]

    print("\n[étape] Retrait ID et ordonnancement des cibles c01…c23…")
    dfX = x_train.drop(columns=["ID"], errors="ignore")
    dfY = y_train.drop(columns=["ID"], errors="ignore")
    dftest = x_test.drop(columns=["ID"], errors="ignore")
    dfY = dfY[[c for c in TARGET_COLS if c in dfY.columns]]
    print(f"  dfX {dfX.shape} | dfY {dfY.shape} | dftest {dftest.shape}")

    dfX, dfY = balance_humidity(dfX, dfY, dftest)

    X_tr = prepare_features(dfX, "train")
    X_te = prepare_features(dftest, "test")

    print("\n[étape] Alignement des colonnes train → test (colonnes manquantes → 0)…")
    missing = [c for c in X_tr.columns if c not in X_te.columns]
    for c in tqdm(missing, desc="  ajout colonnes manquantes", leave=False, unit="col"):
        X_te[c] = 0
    X_te = X_te[X_tr.columns]
    print(f"  colonnes alignées : {X_tr.shape[1]}")

    print("\n[étape] Nettoyage inf / NaN (remplacement par 0)…")
    n_inf_tr = np.isinf(X_tr.values).sum()
    n_nan_tr = np.isnan(X_tr.values).sum()
    X_tr = X_tr.replace([np.inf, -np.inf], 0).fillna(0)
    X_te = X_te.replace([np.inf, -np.inf], 0).fillna(0)
    print(f"  train : {n_inf_tr} inf, {n_nan_tr} NaN corrigés")

    y = dfY.values.astype(np.float64)
    print(f"\n[étape] Matrice cibles y : {y.shape}")

    print("\n[étape] Entraînement des 5 membres + prédiction test (moyenne ensemble)…")
    preds = []
    pbar = tqdm(ENSEMBLE, desc="  membres MultiOutputRegressor", unit="modèle")
    for kind, n_est, depth, leaf, seed in pbar:
        d_str = "∞" if depth is None else str(depth)
        label = f"{kind} depth={d_str} seed={seed}"
        pbar.set_postfix_str(label, refresh=False)
        t1 = time.time()
        base = make_estimator(kind, n_est, depth, leaf, seed)
        model = MultiOutputRegressor(base, n_jobs=6)
        model.fit(X_tr, y)
        p = np.clip(model.predict(X_te.values), 0, 1)
        preds.append(p)
        dt = time.time() - t1
        print(f"  ✓ {label}  prédit {p.shape} en {dt:.1f}s")

    print("\n[étape] Agrégation (moyenne arithmétique) + clip [0,1]…")
    final = np.clip(np.mean(np.stack(preds, axis=0), axis=0), 0, 1)
    print(f"  prédiction finale : min={final.min():.6f} max={final.max():.6f} mean={final.mean():.6f}")

    print("\n[étape] Construction DataFrame soumission…")
    sub = pd.DataFrame(final, columns=TARGET_COLS)
    sub.insert(0, "ID", x_test["ID"].values)

    out_dir = SCRIPT_DIR / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"Random-forest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    print(f"\n[étape] Écriture CSV : {out} …")
    sub.to_csv(out, index=False)
    print(f"  écrit {sub.shape[0]} lignes × {sub.shape[1]} colonnes")

    total = time.time() - t0
    print(f"\n========== Terminé en {total:.1f}s ==========\n")


if __name__ == "__main__":
    main()
