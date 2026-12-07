import os
import pickle
import warnings
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, mannwhitneyu
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, PowerTransformer, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    accuracy_score, matthews_corrcoef, confusion_matrix
)

warnings.filterwarnings("ignore")

META_COLS = [
    "filepath", "filename", "study_code", "group_code", "group_label",
    "target", "subject_id", "walk_number", "duration_s"
]


SUBDOMAIN_LABELS_PL = {
    "F1a_Fourier_Parseval_Harmoniczne": "F1: Fourier — Modulacja Parsevala (AC/DC) i harmoniczne",
    "F1b_Fourier_Widmo_Pasmo_Strefy": "F1: Fourier — Rozkład widma PSD, Roll-off 85% i strefy",
    "F1c_Fourier_Koherencja_Symetria": "F1: Fourier — Koherencja $C_{LR}(f)$, faza i Bilateral HR",
    "F1d_STFT_Niestacjonarnosc": "F1: STFT — Niestacjonarność $f_0(t)$, Flux i PLV",
    "F2a_Autokor_Dekorelacja_WienerKhinchin": "F2: Autokorelacja — Czas dekorelacji Wienera–Chinczyna $\\tau_{0.5}$",
    "F2b_Autokor_Regularnosc_Tlumienie": "F2: Autokorelacja — Regularność $R(\\tau_1), R(\\tau_2)$ i tłumienie",
    "F2c_Korelacja_Przetaczanie_Macierz8x8": "F2: Korelacja wzajemna — Przetaczanie stopy i macierz 8×8",
    "F2d_Korelacja_LR_i_Lokalna": "F2: Korelacja wzajemna L–R i lokalna stabilność $R(\\tau)$",
    "F3a_Shannon_Widmowa_8kan_Podpasma": "F3: Entropia Shannona — Widmowa ($H_{\\mathrm{FFT}}$, 8 kan., podpasma)",
    "F3b_Shannon_JSD_MI_Warunkowa": "F3: Teoria Shannona — Dywergencja JSD i Informacja Wzajemna",
    "F3c_Shannon_STFT_Przestrzenna_Amp": "F3: Entropia Shannona — STFT, przestrzenna, amplitudowa i $H_{\\mathrm{eig}}$",
    "F3d_Entropia_Czasowa_Samp_MSE_Fuzzy_Perm": "F3: Entropia czasowa — SampEn, MSE, FuzzyEn i Bandt–Pompe",
}

RAW_LABELS_PL = {
    "shannon_mb_8ch_min": "Entropia wielopasmowa Shannona (min z 16 kan.) [-]",
    "shannon_spec_8ch_min": "Entropia widmowa Shannona $H_{\\mathrm{FFT}}$ (min z 16 kan.) [-]",
    "shannon_mb_8ch_min_to_max": "Proporcja entropii Shannona min/max wkładki [-]",
    "shannon_amp_8ch_2ndmax": "Entropia amplitudowa Shannona (8 kan., 2. maks.) [-]",
    "shannon_jsd_hf_psd_max": "Dywergencja Jensena–Shannona pięta–przód [bit]",
    "shannon_jsd_lr_8ch": "Dywergencja JSD rozkładu energii 8 czujników L–R [bit]",
    "shannon_stft_mid_min": "Entropia widmowa Shannona w oknach STFT (śródst.) [-]",
    "shannon_band_high": "Entropia Shannona pasma wysokiego (8–20 Hz) [-]",
    "fft_rolloff85_8ch_2ndmin_Hz": "Częstotliwość Roll-off 85% widma (2. min kan.) [Hz]",
    "fft_ac_dc_s5_medmid": "Modulacja Parsevala AC/DC śródstopia przyśr. (S5) [-]",
    "fft_ac_dc_8ch_min": "Modulacja Parsevala AC/DC (min z 16 kanałów) [-]",
    "fft_ac_dc_uni_min": "Modulacja Parsevala AC/DC stopy (gorsza stopa) [-]",
    "fft_8ch_h234_2ndmin": "Stosunek energii harmonicznych $(2..4f_0)/f_0$ [-]",
    "fft_parseval_heel_frac_min": "Udział energii Parsevala pięty (gorsza stopa) [-]",
    "fft_heel_power_si_pct": "Asymetria energii widmowej pięty L–R [%]",
    "fft_hr_bilateral": "Bilateral Harmonic Ratio (FFT, $F_L+F_R$) [-]",
    "stft_f0_cv_pct": "Zmienność chwilowej częstotliwości $f_0(t)$ (STFT) [%]",
    "ac_decorr_8ch_2ndmax": "Czas dekorelacji Wienera–Chinczyna $\\tau_{0.5}/T$ [-]",
    "ac_decorr_s4_max": "Czas dekorelacji $\\tau_{0.5}/T$ śródstopia (S4) [-]",
    "ac_decorr25_8ch_2ndmax": "Czas dekorelacji $\\tau_{0.25}/T$ (2. maks. kan.) [-]",
    "xc_hf_max_peak_min": "Maks. korelacja wzajemna pięta–przodostopie [-]",
    "xc_heel_lr_peak": "Korelacja wzajemna pięt L–R w połowie cyklu [-]",
    "ac_deriv_step_reg_net": "Autokorelacja pochodnej $\\Delta(F_L+F_R)$ w $\\tau_1$ [-]",
    "ac_step_reg_net": "Autokorelacja: regularność kroku $R(\\tau_1)$ [-]",
    "ac_stride_reg_net": "Autokorelacja: regularność cyklu $R(\\tau_2)$ [-]",
    "ac_sym_ratio_net": "Symetria autokorelacji $R(\\tau_1)/R(\\tau_2)$ [-]",
    "xc_ht_zero_lag_max": "Korelacja zerowa pięta–paluch $R_{\\mathrm{HT}}(0)$ [-]",
    "ac_local_tau2_cv_pct": "Zmienność lokalnego okresu autokorelacji $\\tau_2(t)$ [%]",
    "permen_diff_d2": "Entropia permutacyjna (Bandt–Pompe, $F_L-F_R$) [-]",
    "fuzzyen_net": "Entropia rozmyta (Fuzzy Entropy, $F_L+F_R$) [-]",
    "sampen_fore": "Entropia próbkowa przodostopia (Sample Entropy) [-]",
}


def assign_subdomain(col: str) -> str:
    if col.startswith("stft_") or col.startswith("fft_plv_"):
        return "F1d_STFT_Niestacjonarnosc"
    if col.startswith((
        "fft_coh_", "fft_phase_", "fft_hr_bilateral", "fft_hr_si", "fft_net_h",
        "fft_narrow_power_si", "fft_centroid_si", "fft_heel_power_si",
        "fft_mid_power_si", "fft_fore_power_si", "fft_fore_heel_si",
    )):
        return "F1c_Fourier_Koherencja_Symetria"
    if col.startswith((
        "fft_ac_dc_", "fft_h1_dc", "fft_h2_dc", "fft_uni_h", "fft_mid_h234",
        "fft_8ch_h234", "fft_hr_", "fft_heel_hr", "fft_fore_hr", "fft_hnr_",
    )):
        return "F1a_Fourier_Parseval_Harmoniczne"
    if col.startswith("fft_"):
        return "F1b_Fourier_Widmo_Pasmo_Strefy"
    if col.startswith("ac_decorr"):
        return "F2a_Autokor_Dekorelacja_WienerKhinchin"
    if col.startswith((
        "ac_local_", "xc_lr_", "xc_heel_lr", "xc_mid_lr", "xc_fore_lr",
        "xc_homologous_", "ac_uni_si", "ac_heel_si", "ac_fore_si", "xc_8ch_mat_asym",
    )):
        return "F2d_Korelacja_LR_i_Lokalna"
    if col.startswith("xc_"):
        return "F2c_Korelacja_Przetaczanie_Macierz8x8"
    if col.startswith("ac_"):
        return "F2b_Autokor_Regularnosc_Tlumienie"
    if col.startswith(("shannon_jsd_", "shannon_mi_", "shannon_cond_")):
        return "F3b_Shannon_JSD_MI_Warunkowa"
    if col.startswith(("shannon_stft_", "shannon_spatial_", "shannon_amp_", "shannon_eig_")):
        return "F3c_Shannon_STFT_Przestrzenna_Amp"
    if col.startswith("shannon_"):
        return "F3a_Shannon_Widmowa_8kan_Podpasma"
    return "F3d_Entropia_Czasowa_Samp_MSE_Fuzzy_Perm"


def build_domain_structure(math_cols: List[str]) -> Tuple[Dict[str, List[int]], List[str], np.ndarray]:
    dmap: Dict[str, List[int]] = {}
    for idx, c in enumerate(math_cols):
        dmap.setdefault(assign_subdomain(c), []).append(idx)
    dnames = sorted(dmap.keys())
    scale_vec = np.ones(len(math_cols), dtype=float)
    for d in dnames:
        scale_vec[dmap[d]] = 1.0 / np.sqrt(len(dmap[d]))
    scale_vec *= np.sqrt(len(math_cols) / len(dnames))
    return dmap, dnames, scale_vec


def fast_auc_vec(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    ranks = np.apply_along_axis(rankdata, 0, X)
    sum_r1 = np.sum(ranks[y == 1, :], axis=0)
    aucs = (sum_r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return np.maximum(aucs, 1.0 - aucs)


class WinsorBlockScaler(BaseEstimator, TransformerMixin):

    def __init__(self, clip: float = 3.5, block_weights: np.ndarray = None):
        self.clip = clip
        self.block_weights = block_weights

    def fit(self, X, y=None):
        self.sc_ = RobustScaler().fit(X)
        return self

    def transform(self, X):
        Z = self.sc_.transform(X)
        if self.clip is not None:
            Z = np.clip(Z, -self.clip, self.clip)
        if self.block_weights is not None:
            Z = Z * self.block_weights[None, :]
        return Z


class HierarchicalDomainTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, domain_map: Dict[str, List[int]], domain_names: List[str], c_sub: float = 0.03):
        self.domain_map = domain_map
        self.domain_names = domain_names
        self.c_sub = c_sub

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.sub_weights_, self.sub_means_, self.sub_stds_ = [], [], []
        for dn in self.domain_names:
            Xd = X[:, self.domain_map[dn]]
            w = LogisticRegression(C=self.c_sub, max_iter=1000, random_state=42).fit(Xd, y).coef_[0].copy()
            s = Xd @ w
            self.sub_weights_.append(w)
            self.sub_means_.append(float(np.mean(s)))
            self.sub_stds_.append(float(np.std(s)) + 1e-9)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([
            (X[:, self.domain_map[dn]] @ w - mu) / sd
            for dn, w, mu, sd in zip(self.domain_names, self.sub_weights_, self.sub_means_, self.sub_stds_)
        ])


class CompactRawNomogramSelector(BaseEstimator, TransformerMixin):

    def __init__(self, col_names: List[str], k: int = 12, corr_thresh: float = 0.72,
                 min_auc: float = 0.66, c_sel: float = 0.15, min_per_pillar: int = 3):
        self.col_names = list(col_names)
        self.k = k
        self.corr_thresh = corr_thresh
        self.min_auc = min_auc
        self.c_sel = c_sel
        self.min_per_pillar = min_per_pillar

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        aucs = fast_auc_vec(X, y)
        corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)), nan=0.0)
        p1 = set(i for i, c in enumerate(self.col_names) if c.startswith(("fft_", "stft_")))
        p2 = set(i for i, c in enumerate(self.col_names) if c.startswith(("ac_", "xc_")))
        p3 = set(i for i, c in enumerate(self.col_names) if c.startswith(("shannon_", "sampen_", "mse_", "fuzzyen_", "permen_")))

        orth = []
        for idx in np.argsort(-aucs):
            if aucs[idx] < self.min_auc and len(orth) >= self.k + 8:
                break
            if all(corr[idx, s] <= self.corr_thresh for s in orth):
                orth.append(int(idx))
        Xo = X[:, orth]
        est = LogisticRegression(C=self.c_sel, max_iter=1000, random_state=42).fit(Xo, y)
        w = np.abs(est.coef_[0])
        sc = 0.55 * (w / (np.max(w) + 1e-9)) + 0.45 * ((aucs[orth] - 0.5) / (np.max(aucs[orth] - 0.5) + 1e-9))
        ranked = [orth[j] for j in np.argsort(-sc)]

        sel = []
        for pset in (p1, p2, p3):
            cnt = 0
            for idx in ranked:
                if idx in pset and idx not in sel:
                    sel.append(idx)
                    cnt += 1
                    if cnt >= self.min_per_pillar:
                        break
        for idx in ranked:
            if len(sel) >= self.k:
                break
            if idx not in sel:
                sel.append(idx)
        self.keep_idx_ = np.array(sorted(sel), dtype=int)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_idx_]


def evaluate_model_repeated(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, pipeline: Pipeline,
    n_splits: int = 5, n_repeats: int = 10, base_seed: int = 42
) -> Dict[str, object]:
    aucs, f1s, recs, precs, specs, cas, mccs = [], [], [], [], [], [], []
    oof_pred_main = None
    oof_prob_main = None

    for rep in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=base_seed + rep)
        oof_p = np.zeros_like(y)
        oof_s = np.zeros(len(y), dtype=float)
        for tr, te in cv.split(X, y, groups):
            pipeline.fit(X[tr], y[tr])
            oof_p[te] = pipeline.predict(X[te])
            if hasattr(pipeline, "predict_proba"):
                oof_s[te] = pipeline.predict_proba(X[te])[:, 1]
            else:
                oof_s[te] = pipeline.decision_function(X[te])

        aucs.append(roc_auc_score(y, oof_s))
        f1s.append(f1_score(y, oof_p))
        recs.append(recall_score(y, oof_p))
        precs.append(precision_score(y, oof_p, zero_division=0))
        specs.append(recall_score(y, oof_p, pos_label=0))
        cas.append(accuracy_score(y, oof_p))
        mccs.append(matthews_corrcoef(y, oof_p))

        if rep == 0:
            oof_pred_main = oof_p.copy()
            oof_prob_main = oof_s.copy()

    cm_main = confusion_matrix(y, oof_pred_main, labels=[0, 1])
    return {
        "rep_AUC_mean": float(np.mean(aucs)), "rep_AUC_sd": float(np.std(aucs)),
        "rep_F1_mean": float(np.mean(f1s)), "rep_F1_sd": float(np.std(f1s)),
        "rep_Recall_mean": float(np.mean(recs)), "rep_Recall_sd": float(np.std(recs)),
        "rep_Precision_mean": float(np.mean(precs)),
        "rep_Spec_mean": float(np.mean(specs)), "rep_Spec_sd": float(np.std(specs)),
        "rep_CA_mean": float(np.mean(cas)), "rep_CA_sd": float(np.std(cas)),
        "rep_MCC_mean": float(np.mean(mccs)), "rep_MCC_sd": float(np.std(mccs)),

        "cv5_AUC": float(aucs[0]),
        "cv5_F1": float(f1s[0]),
        "cv5_Recall": float(recs[0]),
        "cv5_Spec": float(specs[0]),
        "cv5_CA": float(cas[0]),
        "cv5_MCC": float(mccs[0]),
        "cm": cm_main,
        "y_true": y,
        "oof_pred": oof_pred_main,
        "oof_scores": oof_prob_main,
    }


def run_nested_cv(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray,
    base_pipe: Pipeline, param_grid: Dict[str, list],
    n_repeats: int = 3, base_seed: int = 42
) -> Dict[str, object]:
    aucs, f1s, recs, specs, cas, mccs = [], [], [], [], [], []
    last_params = []
    for rep in range(n_repeats):
        outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=base_seed + rep)
        oof_p = np.zeros_like(y)
        oof_s = np.zeros(len(y), dtype=float)
        rep_params = []
        for tr, te in outer_cv.split(X, y, groups):
            inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=100 + rep)
            gs = GridSearchCV(base_pipe, param_grid, cv=inner_cv, scoring="roc_auc", n_jobs=-1)
            gs.fit(X[tr], y[tr], groups=groups[tr])
            rep_params.append(gs.best_params_)
            oof_p[te] = gs.predict(X[te])
            oof_s[te] = gs.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof_s))
        f1s.append(f1_score(y, oof_p))
        recs.append(recall_score(y, oof_p))
        specs.append(recall_score(y, oof_p, pos_label=0))
        cas.append(accuracy_score(y, oof_p))
        mccs.append(matthews_corrcoef(y, oof_p))
        last_params = rep_params
    return {
        "AUC": float(np.mean(aucs)), "AUC_sd": float(np.std(aucs)),
        "F1": float(np.mean(f1s)), "Recall": float(np.mean(recs)),
        "Spec": float(np.mean(specs)), "CA": float(np.mean(cas)),
        "MCC": float(np.mean(mccs)), "example_params": last_params,
    }


def main():
    script_dir = Path(__file__).resolve().parent
    default_out = str(script_dir.parent / "results")
    parser = argparse.ArgumentParser(description="Ewaluacja modeli DSP i analiza błędów (O!Matko).")
    parser.add_argument("--cache", type=str, default=os.path.join(default_out, "features_cache.parquet"))
    parser.add_argument("--out-dir", type=str, default=default_out)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_parquet(args.cache)
    base_cols = [c for c in df.columns if c.startswith("base_")]
    math_cols = [c for c in df.columns if c not in META_COLS and c not in base_cols]

    X_math = df[math_cols].to_numpy(dtype=float)
    X_base = df[base_cols].to_numpy(dtype=float)
    y = df["target"].to_numpy(dtype=int)
    groups = df["subject_id"].astype(str).to_numpy()

    domain_map, domain_names, block_weights = build_domain_structure(math_cols)

    print("=" * 112)
    print(f"[START] Ewaluacja modeli DSP | N={len(df)} nagrań ({df['subject_id'].nunique()} pacjentów: "
          f"{(y==0).sum()} Control, {(y==1).sum()} PD) | {len(math_cols)} cech DSP")
    print("=" * 112)

    models = [
        ("SVM_RBF_DSP", "SVM (RBF, 3 Filary DSP — wyrównanie blokowe)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
            ("clf", SVC(kernel="rbf", C=3.0, class_weight="balanced", probability=True, random_state=42)),
        ])),
        ("LR_Nomogram_12Block", "LR Matematyka DSP (Nomogram 12 osi 3 Filarów, L2)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
            ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42)),
        ])),
        ("LR_Full_Unweighted", "LR Matematyka DSP (L2 C=0.05, pełna przestrzeń)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
            ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=42)),
        ])),
        ("SVM_Poly_DSP", "SVM (Wielomianowy d=2, 12 Poddomen DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
            ("dom", HierarchicalDomainTransformer(domain_map, domain_names, c_sub=0.03)),
            ("clf", SVC(kernel="poly", degree=2, coef0=1.0, C=2.0, probability=True, random_state=42)),
        ])),
        ("SVM_Linear_DSP", "SVM (Liniowy, 3 Filary DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
            ("clf", SVC(kernel="linear", C=0.02, class_weight="balanced", probability=True, random_state=42)),
        ])),
        ("LR_Compact_12Raw", "LR Kompaktowy (12 surowych biomarkerów DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
            ("sel", CompactRawNomogramSelector(math_cols, k=12, corr_thresh=0.72, min_auc=0.66, c_sel=0.15, min_per_pillar=3)),
            ("clf", LogisticRegression(C=0.15, max_iter=1000, random_state=42)),
        ])),
        ("GaussianNB_DSP", "Naiwny Klasyfikator Bayesa (12 Poddomen DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
            ("dom", HierarchicalDomainTransformer(domain_map, domain_names, c_sub=0.03)),
            ("clf", GaussianNB()),
        ])),
        ("GAM_Spline_DSP", "GAM (Splajny + LR, 12 Poddomen DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
            ("dom", HierarchicalDomainTransformer(domain_map, domain_names, c_sub=0.03)),
            ("sp", SplineTransformer(n_knots=3, degree=2, include_bias=False)),
            ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=42)),
        ])),
        ("Baseline_Mech_LR", "Baseline: LR Klasyczna biomechanika (6 cech)", X_base, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ])),
    ]

    eval_results: Dict[str, Dict[str, object]] = {}
    summary_rows = []
    for key, label, X_mat, pipe in models:
        res = evaluate_model_repeated(X_mat, y, groups, pipe, n_splits=5, n_repeats=10, base_seed=42)
        eval_results[key] = res
        tn, fp, fn, tp = res["cm"].ravel()
        summary_rows.append({
            "Key": key,
            "Model": label,
            "AUC_10x5": round(res["rep_AUC_mean"], 4),
            "AUC_SD": round(res["rep_AUC_sd"], 4),
            "F1_10x5": round(res["rep_F1_mean"], 4),
            "Recall_10x5": round(res["rep_Recall_mean"], 4),
            "Spec_10x5": round(res["rep_Spec_mean"], 4),
            "CA_10x5": round(res["rep_CA_mean"], 4),
            "MCC_10x5": round(res["rep_MCC_mean"], 4),
            "AUC_5fold": round(res["cv5_AUC"], 4),
            "F1_5fold": round(res["cv5_F1"], 4),
            "Recall_5fold": round(res["cv5_Recall"], 4),
            "Spec_5fold": round(res["cv5_Spec"], 4),
            "CA_5fold": round(res["cv5_CA"], 4),
            "MCC_5fold": round(res["cv5_MCC"], 4),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(args.out_dir, "wyniki_modeli_plakat.csv"), index=False)

    print("\n=== TABELA WYNIKÓW: 10×5 REPEATED STRATIFIED GROUP CV (50 FOLDÓW) + 5-FOLD (SEED=42) ===")
    cols_show = ["Model", "AUC_10x5", "F1_10x5", "Recall_10x5", "Spec_10x5", "CA_10x5", "MCC_10x5", "CA_5fold", "F1_5fold"]
    print(df_summary[cols_show].to_string(index=False))

    print("\n=== WERYFIKACJA STABILNOŚCI: NESTED 3×(5×4) STRATIFIED GROUP CV ===")
    nested_rows = []
    for nname, X_use, base_p, grid in [
        ("SVM (RBF, BlockEq DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
            ("clf", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
        ]), {"clf__C": [1.5, 2.5, 3.0, 4.0, 5.0]}),
        ("LR (L2, BlockEq 12-osiowy Nomogram DSP)", X_math, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]), {"clf__C": [0.02, 0.05, 0.08, 0.15]}),
        ("Baseline: LR Klasyczna biomechanika (6 cech)", X_base, Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", PowerTransformer(method="yeo-johnson")),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]), {"clf__C": [0.1, 0.25, 0.5, 1.0, 2.0]}),
    ]:
        nres = run_nested_cv(X_use, y, groups, base_p, grid, n_repeats=3, base_seed=42)
        nested_rows.append({
            "Model": nname,
            "Nested_AUC": round(nres["AUC"], 4),
            "Nested_AUC_SD": round(nres["AUC_sd"], 4),
            "Nested_F1": round(nres["F1"], 4),
            "Nested_Recall": round(nres["Recall"], 4),
            "Nested_Spec": round(nres["Spec"], 4),
            "Nested_CA": round(nres["CA"], 4),
            "Nested_MCC": round(nres["MCC"], 4),
        })
        print(f"  {nname:<42} | AUC={nres['AUC']:.4f}±{nres['AUC_sd']:.3f} | F1={nres['F1']:.4f} | "
              f"Rec={nres['Recall']:.4f} | Spec={nres['Spec']:.4f} | CA={nres['CA']:.4f} | MCC={nres['MCC']:.4f}")
    pd.DataFrame(nested_rows).to_csv(os.path.join(args.out_dir, "nested_cv_stability.csv"), index=False)

    print("\n=== ANALIZA BŁĘDÓW (OOF 5-FOLD STRATIFIED GROUP CV, N=165) ===")
    df_err = df[["filename", "subject_id", "study_code", "group_code", "target", "duration_s"]].copy()
    df_err["prob_svm"] = eval_results["SVM_RBF_DSP"]["oof_scores"]
    df_err["pred_svm"] = eval_results["SVM_RBF_DSP"]["oof_pred"]
    df_err["err_svm"] = (df_err["pred_svm"] != df_err["target"]).astype(int)
    df_err["prob_lr"] = eval_results["LR_Nomogram_12Block"]["oof_scores"]
    df_err["pred_lr"] = eval_results["LR_Nomogram_12Block"]["oof_pred"]
    df_err["err_lr"] = (df_err["pred_lr"] != df_err["target"]).astype(int)
    df_err.to_csv(os.path.join(args.out_dir, "error_analysis_patients.csv"), index=False)

    for mlabel, pcol, prcol in [("SVM RBF DSP", "pred_svm", "prob_svm"), ("LR Nomogram 12-osiowy DSP", "pred_lr", "prob_lr")]:
        print(f"\n--- {mlabel} (podział na badania PhysioNet) ---")
        for sc, grp in df_err.groupby("study_code"):
            fn_c = int(((grp["target"] == 1) & (grp[pcol] == 0)).sum())
            fp_c = int(((grp["target"] == 0) & (grp[pcol] == 1)).sum())
            print(f"  Badanie {sc} (n={len(grp):2d}, Co={(grp['target']==0).sum():2d}, PD={(grp['target']==1).sum():2d}): "
                  f"AUC={roc_auc_score(grp['target'], grp[prcol]):.4f} | CA={accuracy_score(grp['target'], grp[pcol]):.4f} | "
                  f"F1={f1_score(grp['target'], grp[pcol]):.4f} | FN={fn_c}, FP={fp_c}")
        fn_list = df_err[(df_err["target"] == 1) & (df_err[pcol] == 0)].sort_values(prcol)
        fp_list = df_err[(df_err["target"] == 0) & (df_err[pcol] == 1)].sort_values(prcol, ascending=False)
        print(f"  FN ({len(fn_list)}): " + ", ".join(f"{r.filename}({r[prcol]:.2f})" for _, r in fn_list.head(6).iterrows()))
        print(f"  FP ({len(fp_list)}): " + ", ".join(f"{r.filename}({r[prcol]:.2f})" for _, r in fp_list.head(6).iterrows()))

    lr_full_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", WinsorBlockScaler(clip=3.5, block_weights=block_weights)),
        ("clf", LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    lr_full_pipe.fit(X_math, y)
    X_scaled_full = lr_full_pipe.named_steps["sc"].transform(lr_full_pipe.named_steps["imp"].transform(X_math))
    w_full = lr_full_pipe.named_steps["clf"].coef_[0]
    b0_full = float(lr_full_pipe.named_steps["clf"].intercept_[0])

    block_contrib = np.column_stack([X_scaled_full[:, domain_map[dn]] @ w_full[domain_map[dn]] for dn in domain_names])

    block_mu = block_contrib.mean(axis=0)
    block_sd = block_contrib.std(axis=0) + 1e-12
    block_z = (block_contrib - block_mu) / block_sd
    block_intercept = float(b0_full + np.sum(block_mu))
    block_betas = block_sd.copy()

    eta_direct = b0_full + X_scaled_full @ w_full
    eta_decomp = block_intercept + block_z @ block_betas
    max_diff = float(np.max(np.abs(eta_direct - eta_decomp)))
    assert max_diff < 1e-10, f"Błąd dekompozycji nomogramu: {max_diff}"
    print(f"\n[OK] Dokładna dekompozycja 12-osiowego Nomogramu LR (max |Δη| = {max_diff:.2e})")

    compact_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", WinsorBlockScaler(clip=4.0, block_weights=None)),
        ("sel", CompactRawNomogramSelector(math_cols, k=12, corr_thresh=0.72, min_auc=0.66, c_sel=0.15, min_per_pillar=3)),
        ("clf", LogisticRegression(C=0.15, max_iter=1000, random_state=42)),
    ])
    compact_pipe.fit(X_math, y)
    compact_idx = compact_pipe.named_steps["sel"].keep_idx_
    compact_cols = [math_cols[i] for i in compact_idx]
    print(f"\n[INFO] 12 surowych biomarkerów DSP (drugi nomogram porównawczy):")
    for i, c in enumerate(compact_cols, 1):
        co_m = df.loc[y == 0, c].median()
        pt_m = df.loc[y == 1, c].median()
        u_auc = roc_auc_score(y, df[c])
        u_auc = max(u_auc, 1.0 - u_auc)
        print(f"  {i:2d}. {c:<34} | AUC={u_auc:.3f} | Co={co_m:7.3f} | PD={pt_m:7.3f}")

    flagship_cols = [
        "shannon_mb_8ch_min", "shannon_spec_8ch_min", "shannon_jsd_hf_psd_max",
        "shannon_amp_8ch_2ndmax", "shannon_stft_mid_min", "shannon_jsd_lr_8ch",
        "fft_rolloff85_8ch_2ndmin_Hz", "fft_ac_dc_s5_medmid", "fft_hr_bilateral",
        "fft_parseval_heel_frac_min", "fft_heel_power_si_pct", "stft_f0_cv_pct",
        "ac_decorr_8ch_2ndmax", "xc_hf_max_peak_min", "ac_deriv_step_reg_net",
        "xc_heel_lr_peak", "ac_step_reg_net", "ac_stride_reg_net",
        "permen_diff_d2", "fuzzyen_net", "sampen_fore",
    ]
    stat_rows = []
    for c in flagship_cols:
        v0 = df.loc[y == 0, c].dropna().to_numpy()
        v1 = df.loc[y == 1, c].dropna().to_numpy()
        _, pval = mannwhitneyu(v0, v1, alternative="two-sided")
        auc_v = roc_auc_score(y, df[c].to_numpy(dtype=float))
        stat_rows.append({
            "feature": c,
            "label_pl": RAW_LABELS_PL.get(c, c),
            "pillar": "F1: Fourier/STFT" if c.startswith(("fft_", "stft_")) else (
                "F2: Autokorelacja" if c.startswith(("ac_", "xc_")) else "F3: Entropia/Shannon"
            ),
            "median_Co": float(np.median(v0)),
            "iqr_Co": float(np.percentile(v0, 75) - np.percentile(v0, 25)),
            "median_PD": float(np.median(v1)),
            "iqr_PD": float(np.percentile(v1, 75) - np.percentile(v1, 25)),
            "AUC": float(max(auc_v, 1.0 - auc_v)),
            "direction_PD": "↑ PD" if auc_v >= 0.5 else "↓ PD",
            "p_value": float(pval),
        })
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(args.out_dir, "statystyki_biomarkerow_plakat.csv"), index=False)

    artifacts = {
        "math_cols": math_cols,
        "base_cols": base_cols,
        "domain_map": domain_map,
        "domain_names": domain_names,
        "subdomain_labels_pl": SUBDOMAIN_LABELS_PL,
        "raw_labels_pl": RAW_LABELS_PL,
        "eval_results": eval_results,
        "df_summary": df_summary,
        "nested_rows": nested_rows,
        "df_err": df_err,
        "df_stats": df_stats,
        "block_nomogram": {
            "domain_names": domain_names,
            "z_scores": block_z,
            "betas": block_betas,
            "intercept": block_intercept,
            "mu": block_mu,
            "sd": block_sd,
            "y": y,
        },
        "compact_nomogram": {
            "cols": compact_cols,
            "col_indices": compact_idx,
            "pipe": compact_pipe,
            "y": y,
        },
    }
    pkl_path = os.path.join(args.out_dir, "eval_artifacts.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"\n[OK] Zapisano komplet wyników i artefaktów ewaluacji: {pkl_path}")


if __name__ == "__main__":
    main()
