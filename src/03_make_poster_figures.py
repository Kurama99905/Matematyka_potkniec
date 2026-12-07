import os
import sys
import pickle
import warnings
import importlib.util
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod01 = _load_mod("mod01_extract", SCRIPT_DIR / "01_extract_features.py")
mod02 = _load_mod("mod02_eval", SCRIPT_DIR / "02_train_evaluate.py")
sys.modules["__main__"].WinsorBlockScaler = mod02.WinsorBlockScaler
sys.modules["__main__"].HierarchicalDomainTransformer = mod02.HierarchicalDomainTransformer
sys.modules["__main__"].CompactRawNomogramSelector = mod02.CompactRawNomogramSelector

warnings.filterwarnings("ignore")


for _style in ["Regular", "Bold", "Italic", "BoldItalic"]:
    _fp = f"/usr/share/texlive/texmf-dist/fonts/opentype/public/newpx/TeXGyrePagellaX-{_style}.otf"
    if os.path.exists(_fp):
        fm.fontManager.addfont(_fp)


PAPER_ECRU = "#F2ECDD"
PAPER_LIGHT = "#F8F4E9"
INK = "#26232B"
BODY = "#36323A"
SLATE = "#5B5760"
GRID = "#CFC3AB"
AXIS_C = "#B9AC93"

COL_CO = "#2B6E6A"
COL_PT = "#B4432F"
COL_F1 = "#2F4C80"
COL_F2 = "#4F7F4B"
COL_F3 = "#85385F"
COL_BIO = "#5B5760"

MM_TO_IN = 1.0 / 25.4
SAVE_DPI = 300


def configure_wada_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre PagellaX", "TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre PagellaX",
        "mathtext.it": "TeX Gyre PagellaX:italic",
        "mathtext.bf": "TeX Gyre PagellaX:bold",
        "axes.edgecolor": AXIS_C,
        "axes.linewidth": 1.2,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": BODY,
        "ytick.color": BODY,
        "xtick.major.size": 4.8,
        "ytick.major.size": 4.8,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "text.color": INK,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.transparent": True,
        "legend.frameon": False,
    })


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS_C)
    ax.spines["bottom"].set_color(AXIS_C)
    ax.grid(False)
    ax.set_axisbelow(True)


def pick_pair(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    return df[df["subject_id"] == "SiCo13"].iloc[0], df[df["subject_id"] == "SiPt07"].iloc[0]


def make_fig1_b1(co_row: pd.Series, pt_row: pd.Series, out_path: str):
    configure_wada_style()
    df_co = mod01.load_gait_file(co_row["filepath"])
    df_pt = mod01.load_gait_file(pt_row["filepath"])

    fig = plt.figure(figsize=(305 * MM_TO_IN, 172 * MM_TO_IN), dpi=SAVE_DPI)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.00], hspace=0.39,
                              left=0.082, right=0.985, top=0.892, bottom=0.130)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0],
                                              width_ratios=[1.0, 1.06], hspace=0.24, wspace=0.22)

    leg_handles = [
        mpatches.Patch(facecolor=COL_CO, label="Osoba zdrowa (SiCo13)"),
        mpatches.Patch(facecolor=COL_PT, label="Choroba Parkinsona (PD, SiPt07)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.998),
               ncol=2, fontsize=16.5, frameon=False, handlelength=1.9, columnspacing=1.8)

    rows_spec = [
        (0, df_co, co_row, COL_CO, "Zdrowy · SiCo13"),
        (1, df_pt, pt_row, COL_PT, "Parkinson · SiPt07"),
    ]
    for r_idx, df_raw, meta, color, tag_lbl in rows_spec:
        t = df_raw["Time"].to_numpy(dtype=float)
        fs = 1.0 / float(np.median(np.diff(t)))
        sig_l = df_raw["Total_L"].to_numpy(dtype=float)
        sig_r = df_raw["Total_R"].to_numpy(dtype=float)
        sig_net = sig_l + sig_r

        ax_t = fig.add_subplot(gs_top[r_idx, 0])
        t_start = t[0] + max(10.0, (t[-1] - t[0]) * 0.25)
        m6 = (t >= t_start) & (t <= t_start + 6.0)
        t_rel = t[m6] - t[m6][0]

        ax_t.fill_between(t_rel, 0, sig_l[m6], color=color, alpha=0.18, linewidth=0)
        ax_t.plot(t_rel, sig_l[m6], color=color, linewidth=2.5)
        ax_t.set_xlim(0, 6.0)
        ax_t.set_ylim(0, 1480)
        ax_t.set_yticks([0, 500, 1000])
        ax_t.tick_params(labelsize=14.2)
        clean_ax(ax_t)
        ax_t.text(0.02, 0.98, tag_lbl, transform=ax_t.transAxes, ha="left", va="top",
                  fontsize=15.0, fontweight="bold", color=color)
        if r_idx == 0:
            ax_t.set_title("1. Surowy nacisk 1 stopy VGRF (6 s)", fontsize=16.4, fontweight="bold", loc="left", pad=8)
            ax_t.set_xticklabels([])
        else:
            ax_t.set_xlabel("Czas [s]", fontsize=15.0, fontweight="bold", labelpad=3)
        ax_t.set_ylabel("Siła [N]", fontsize=14.2, fontweight="bold")

        ax_f = fig.add_subplot(gs_top[r_idx, 1])
        n_trim = int(round(2.0 * fs))
        net_trim = sig_net[n_trim:-n_trim] if len(sig_net) > 2 * n_trim + 500 else sig_net
        freqs, psd = mod01.compute_welch_psd(net_trim, fs=fs, nperseg=2048, nfft=8192)
        band = (freqs >= 0.2) & (freqs <= 4.5)
        f_b = freqs[band]
        p_norm = psd[band] / (np.max(psd[band]) + 1e-12)

        ax_f.fill_between(f_b, 0, p_norm, color=color, alpha=0.25, linewidth=0, zorder=2)
        ax_f.plot(f_b, p_norm, color=color, linewidth=2.6, zorder=3)

        f0 = float(meta["fft_f0_Hz"])
        for h, lbl, y_p in [(1, "$f_0$", 0.85), (2, "$2f_0$", 0.98)]:
            hf = h * f0
            ax_f.axvline(hf, color=AXIS_C, linestyle=":", linewidth=1.2, zorder=1)
            ax_f.text(hf + 0.09, y_p, lbl, fontsize=15.2, fontweight="bold", color=INK)

        h_net = float(meta["shannon_spec_net"])
        ax_f.text(0.98, 0.96, f"$H_{{\\Sigma}} = {h_net:.2f}$",
                  transform=ax_f.transAxes, ha="right", va="top",
                  fontsize=17.0, fontweight="bold", color=color)
        ax_f.text(0.98, 0.50 if r_idx == 0 else 0.46,
                  "symetria L/P → $2f_0$" if r_idx == 0 else "asymetria L/P → $f_0$",
                  transform=ax_f.transAxes, ha="right", va="center",
                  fontsize=14.2, style="italic", color=INK)

        ax_f.set_xlim(0.2, 4.5)
        ax_f.set_xticks([1.0, 2.0, 3.0, 4.0])
        ax_f.set_ylim(0.0, 1.25)
        ax_f.set_yticks([0.0, 0.5, 1.0])
        ax_f.tick_params(labelsize=14.2)
        clean_ax(ax_f)
        if r_idx == 0:
            ax_f.set_title("2. Widmo Fouriera sumy stóp ($F_L{+}F_R$)", fontsize=16.4, fontweight="bold", loc="left", pad=8)
            ax_f.set_xticklabels([])
        else:
            ax_f.set_xlabel("Częstotliwość [Hz]", fontsize=15.0, fontweight="bold", labelpad=3)

    ax_ac = fig.add_subplot(outer[1])
    max_cycles = 1.65

    ax_ac.axvspan(0.42, 0.58, color="#E4D9C3", alpha=0.55, zorder=0)
    for x_ref in [0.5, 1.0, 1.5]:
        ax_ac.axvline(x_ref, color=AXIS_C, linestyle="--" if x_ref in (0.5, 1.0) else ":",
                      linewidth=1.3 if x_ref in (0.5, 1.0) else 0.9, alpha=0.85, zorder=1)

    for df_raw, meta, color in [(df_co, co_row, COL_CO), (df_pt, pt_row, COL_PT)]:
        t = df_raw["Time"].to_numpy(dtype=float)
        fs = 1.0 / float(np.median(np.diff(t)))
        n_trim = int(round(2.0 * fs))
        net = (df_raw["Total_L"] + df_raw["Total_R"]).to_numpy(dtype=float)[n_trim:-n_trim]
        t_str = 1.0 / float(meta["fft_f0_Hz"])
        ac = mod01.compute_unbiased_autocorr(net, int(np.ceil(max_cycles * t_str * fs)) + 5)
        lags_norm = np.arange(len(ac)) / (fs * t_str)
        ax_ac.plot(lags_norm, ac, color=color, linewidth=3.2, zorder=3)

        for c0, c1, tag in [(0.35, 0.65, "1 krok"), (0.82, 1.18, "2 kroki")]:
            i0, i1 = int(c0 * t_str * fs), min(len(ac) - 1, int(c1 * t_str * fs))
            pk = i0 + int(np.argmax(ac[i0:i1 + 1]))
            if color == COL_PT and tag == "1 krok":
                ax_ac.scatter([lags_norm[pk]], [ac[pk]], facecolor="none", edgecolor=COL_PT, s=360, linewidth=2.8, zorder=6)
                ax_ac.scatter([lags_norm[pk]], [ac[pk]], color=COL_PT, s=105, zorder=7, edgecolor=PAPER_ECRU, linewidth=1.6)
                ax_ac.annotate(
                    f"PD po 1 kroku: {ac[pk]:.2f} (brak symetrii L/P)".replace("-", "−"),
                    xy=(lags_norm[pk], ac[pk] - 0.06), xytext=(lags_norm[pk], -0.46),
                    fontsize=14.4, fontweight="bold", color=COL_PT, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=PAPER_ECRU, edgecolor="none", alpha=0.72),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.38", color=COL_PT, lw=2.0),
                    zorder=8,
                )
            else:
                ax_ac.scatter([lags_norm[pk]], [ac[pk]], color=color, s=105, zorder=5, edgecolor=PAPER_ECRU, linewidth=1.6)
                if color == COL_CO and tag == "1 krok":
                    tx, ty, ha_s, lbl_txt = lags_norm[pk], ac[pk] + 0.19, "center", f"1 krok ($T/2$): +{ac[pk]:.2f}"
                elif color == COL_CO and tag == "2 kroki":
                    tx, ty, ha_s, lbl_txt = lags_norm[pk] + 0.05, ac[pk] + 0.17, "left", f"2 kroki ($T$): +{ac[pk]:.2f}"
                else:
                    tx, ty, ha_s, lbl_txt = lags_norm[pk] + 0.06, ac[pk] - 0.10, "left", f"PD po 2 krokach: +{ac[pk]:.2f}"
                ax_ac.text(tx, ty, lbl_txt, fontsize=14.4, fontweight="bold", color=color, ha=ha_s, va="center",
                           bbox=dict(boxstyle="round,pad=0.14", facecolor=PAPER_ECRU, edgecolor="none", alpha=0.72),
                           zorder=7)

    ax_ac.axhline(0.0, color=AXIS_C, linewidth=1.1)
    ax_ac.set_title("3. Autokorelacja sumy stóp $R_{xx}(\\tau/T)$: test symetrii po 1 kroku ($T/2$)",
                    fontsize=16.0, fontweight="bold", loc="left", pad=8)
    ax_ac.set_xlabel("Opóźnienie $\\tau/T$ [cykle dwukrokowe L+P: 0.5 = 1 krok, 1.0 = 2 kroki]",
                     fontsize=14.6, fontweight="bold", labelpad=3)
    ax_ac.set_ylabel("$R_{xx}(\\tau/T)$", fontsize=14.8, fontweight="bold")
    ax_ac.set_xlim(0.0, max_cycles)
    ax_ac.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_ac.set_xticklabels(["0\n(start)", "0.5\n(1 krok)", "1.0\n(2 kroki)", "1.5\n(3 kroki)"])
    ax_ac.set_ylim(-0.68, 1.18)
    ax_ac.tick_params(labelsize=13.8)
    clean_ax(ax_ac)

    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("[B1 FIG 1]", out_path)


def make_fig2_b1(df: pd.DataFrame, artifacts: Dict[str, object], out_path: str):
    configure_wada_style()
    df_stats = artifacts["df_stats"].set_index("feature")

    fig = plt.figure(figsize=(305 * MM_TO_IN, 105 * MM_TO_IN), dpi=SAVE_DPI)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.28], left=0.002, right=0.996, top=0.922, bottom=0.215, wspace=0.055)

    ax_b = fig.add_subplot(gs[0, 0])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(-0.3, 10.4)
    ax_b.axis("off")

    rows = [
        ("F1", "Fourier", "roll-off 85% (1 czuj.)", df_stats.loc["fft_rolloff85_8ch_2ndmin_Hz", "AUC"], COL_F1),
        ("F2", "Autokorelacja", "dekorelacja $\\tau_{0.5}/T$", df_stats.loc["ac_decorr_8ch_2ndmax", "AUC"], COL_F2),
        ("F3", "Shannon", "entropia $H_{\\min}$", df_stats.loc["shannon_spec_8ch_min", "AUC"], COL_F3),
        ("", "Biomechanika", "6 cech klasycznych", artifacts["eval_results"]["Baseline_Mech_LR"]["cv5_AUC"], COL_BIO),
    ]
    ax_b.text(0.02, 10.10, "Pojedyncza cecha", ha="left", va="top", fontsize=18.4, style="italic", color=SLATE)
    ax_b.text(9.98, 10.10, "AUC", ha="right", va="top", fontsize=18.4, style="italic", color=SLATE)
    ax_b.plot([0.02, 9.98], [8.65, 8.65], color=INK, linewidth=1.6)
    y_rows = [7.45, 5.38, 3.30, 0.98]
    for (tag, name, sub, auc_v, col), yc in zip(rows, y_rows):
        if tag == "":
            ax_b.plot([0.02, 9.98], [yc + 1.15, yc + 1.15], color=AXIS_C, linewidth=1.1, linestyle=(0, (4, 3)))
        lbl = f"{tag}  {name}" if tag else name
        ax_b.text(0.02, yc + 0.38, lbl, ha="left", va="center", fontsize=20.6, fontweight="bold", color=col)
        ax_b.text(0.02, yc - 0.56, sub, ha="left", va="center", fontsize=17.2, style="italic", color=SLATE)
        ax_b.text(9.98, yc + 0.05, f"{auc_v:.3f}", ha="right", va="center", fontsize=23.6, fontweight="bold", color=col)
    ax_b.plot([0.02, 9.98], [-0.15, -0.15], color=INK, linewidth=1.6)

    ax = fig.add_subplot(gs[0, 1])
    col = "shannon_spec_8ch_min"
    co = df.loc[df["target"] == 0, col].dropna().to_numpy(dtype=float)
    pt = df.loc[df["target"] == 1, col].dropna().to_numpy(dtype=float)
    lo = min(np.percentile(co, 1), np.percentile(pt, 1))
    hi = max(np.percentile(co, 99), np.percentile(pt, 99))
    xg = np.linspace(lo, hi, 350)
    y_co = gaussian_kde(co[(co >= lo) & (co <= hi)])(xg)
    y_pt = gaussian_kde(pt[(pt >= lo) & (pt <= hi)])(xg)

    max_y = max(float(np.max(y_co)), float(np.max(y_pt)))
    ax.set_ylim(0.0, max_y * 1.44)
    clean_ax(ax)
    ax.spines["left"].set_visible(False)

    ax.fill_between(xg, 0, y_co, color=COL_CO, alpha=0.30, linewidth=0)
    ax.plot(xg, y_co, color=COL_CO, linewidth=3.4)
    ax.vlines(np.median(co), 0.0, max_y * 1.03, color=COL_CO, linestyle="--", linewidth=2.4)

    ax.fill_between(xg, 0, y_pt, color=COL_PT, alpha=0.30, linewidth=0)
    ax.plot(xg, y_pt, color=COL_PT, linewidth=3.4)
    ax.vlines(np.median(pt), 0.0, max_y * 1.03, color=COL_PT, linestyle="--", linewidth=2.4)

    ax.text(np.median(pt) - 0.023, max_y * 0.80, "Parkinson\n(med. 0.35)", ha="right", va="center",
            fontsize=17.4, fontweight="bold", color=COL_PT)
    ax.text(np.median(co) + 0.023, max_y * 0.80, "Zdrowi\n(med. 0.39)", ha="left", va="center",
            fontsize=17.4, fontweight="bold", color=COL_CO)

    ax.text(0.0, 1.035, "F3  Entropia $H_{\\min}$", transform=ax.transAxes, ha="left", va="top",
            fontsize=18.8, fontweight="bold", color=COL_F3)
    ax.text(1.0, 1.035, f"AUC {df_stats.loc[col, 'AUC']:.3f} (CI 0.79–0.91)", transform=ax.transAxes, ha="right", va="top",
            fontsize=17.0, fontweight="bold", color=COL_F3)

    ax.set_xticks([0.30, 0.34, 0.38, 0.42, 0.46])
    ax.set_xlabel("Entropia widmowa 1 czujnika $H_{\\min}$", fontsize=17.4, fontweight="bold", color=INK, labelpad=4)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=16.4, colors=INK)

    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("[B1 FIG 2]", out_path)


def make_fig3_b1(df: pd.DataFrame, artifacts: Dict[str, object], co_row: pd.Series, pt_row: pd.Series, out_path: str):
    configure_wada_style()
    bn = artifacts["block_nomogram"]
    domain_names = bn["domain_names"]
    Z = bn["z_scores"]
    betas = bn["betas"]
    intercept = bn["intercept"]
    y = bn["y"]

    co_idx = int(df.index[df["subject_id"] == co_row["subject_id"]][0])
    pt_idx = int(df.index[df["subject_id"] == pt_row["subject_id"]][0])

    short_labels = {
        "F3b_Shannon_JSD_MI_Warunkowa": ("F3", "Dywergencja JSD i MI", COL_F3),
        "F1a_Fourier_Parseval_Harmoniczne": ("F1", "Bilans Parsevala i harm.", COL_F1),
        "F2b_Autokor_Regularnosc_Tlumienie": ("F2", "Regularność $R(T/2), R(T)$", COL_F2),
        "F1c_Fourier_Koherencja_Symetria": ("F1", "Koherencja L/P i faza", COL_F1),
        "F1b_Fourier_Widmo_Pasmo_Strefy": ("F1", "Widmo PSD i roll-off 85%", COL_F1),
        "F3a_Shannon_Widmowa_8kan_Podpasma": ("F3", "Entropia widmowa $H_{\\mathrm{FFT}}$", COL_F3),
    }

    order = sorted(
        range(len(domain_names)),
        key=lambda j: np.percentile(Z[:, j] * betas[j], 99) - np.percentile(Z[:, j] * betas[j], 1),
        reverse=True,
    )
    top6 = order[:6]
    rest = order[6:]

    specs = []
    for j in top6:
        dn = domain_names[j]
        tag, lbl, pcol = short_labels[dn]
        c = Z[:, j] * betas[j]
        c_lo, c_hi = float(np.min(c)), float(np.max(c))
        specs.append({
            "tag": tag, "label": lbl, "p_col": pcol, "vals": c,
            "c_min": c_lo, "c_max": c_hi, "span": c_hi - c_lo,
            "val_co": float(c[co_idx]), "val_pt": float(c[pt_idx]),
        })
    c_rest = Z[:, rest] @ betas[rest]
    r_lo, r_hi = float(np.min(c_rest)), float(np.max(c_rest))
    specs.append({
        "tag": "F1–3", "label": "Pozostałe 6 bloków", "p_col": SLATE, "vals": c_rest,
        "c_min": r_lo, "c_max": r_hi, "span": r_hi - r_lo,
        "val_co": float(c_rest[co_idx]), "val_pt": float(c_rest[pt_idx]),
    })

    s_max = max(d["span"] for d in specs) + 1e-12
    sum_c_min = sum(d["c_min"] for d in specs)

    def val_to_pts(sp, val):
        return 100.0 * (val - sp["c_min"]) / s_max

    all_tp = np.zeros(len(y))
    for sp in specs:
        all_tp += 100.0 * (sp["vals"] - sp["c_min"]) / s_max

    def prob_to_tp(p: float) -> float:
        return 100.0 * (float(np.log(p / (1.0 - p))) - intercept - sum_c_min) / s_max

    tp_min = min(float(np.percentile(all_tp, 1)), prob_to_tp(0.05))
    tp_max = max(float(np.percentile(all_tp, 99)), prob_to_tp(0.95))
    pad = 0.05 * (tp_max - tp_min)
    tp_min, tp_max = tp_min - pad, tp_max + pad

    def tp_to_x(tp):
        return 100.0 * (tp - tp_min) / (tp_max - tp_min)

    tp_co_sum = sum(val_to_pts(sp, sp["val_co"]) for sp in specs)
    tp_pt_sum = sum(val_to_pts(sp, sp["val_pt"]) for sp in specs)
    p_co = 1.0 / (1.0 + np.exp(-(intercept + float(Z[co_idx] @ betas))))
    p_pt = 1.0 / (1.0 + np.exp(-(intercept + float(Z[pt_idx] @ betas))))

    fig, ax = plt.subplots(figsize=(306 * MM_TO_IN, 155 * MM_TO_IN), dpi=SAVE_DPI)
    plt.subplots_adjust(left=0.001, right=0.998, top=0.922, bottom=0.01)

    n_rows = len(specs)
    row_step = 1.32
    y_rows = [2.78 + (n_rows - 1 - i) * row_step for i in range(n_rows)]
    y_pts_ax = y_rows[0] + 1.56
    y_sep = 1.82
    y_tot_ax = 0.68
    y_prob_ax = -0.84

    for pt in range(0, 101, 20):
        ax.plot([pt, pt], [y_sep + 0.12, y_pts_ax], color=GRID, linewidth=1.0, alpha=0.65, zorder=0)

    ax.plot([0, 100], [y_pts_ax, y_pts_ax], color=INK, linewidth=2.6, solid_capstyle="butt")
    for pt in range(0, 101, 20):
        ax.plot([pt, pt], [y_pts_ax, y_pts_ax + 0.19], color=INK, linewidth=1.7)
        ax.text(pt, y_pts_ax + 0.28, f"{pt}", ha="center", va="bottom", fontsize=18.0, fontweight="bold", color=INK)
    ax.text(-3.5, y_pts_ax + 0.05, "PUNKTY", ha="right", va="center", fontsize=18.2, fontweight="bold", color=INK)

    ax.text(0.0, y_pts_ax - 0.18, "← profil zdrowy", ha="left", va="top", fontsize=16.6, style="italic", fontweight="bold", color=COL_CO)
    ax.text(100.0, y_pts_ax - 0.18, "profil PD →", ha="right", va="top", fontsize=16.6, style="italic", fontweight="bold", color=COL_PT)

    co_xs, co_ys, pt_xs, pt_ys = [], [], [], []
    for row_i, sp in enumerate(specs):
        y_pos = y_rows[row_i]
        max_pts = 100.0 * sp["span"] / s_max

        ax.plot([-116.5, -116.5], [y_pos - 0.36, y_pos + 0.36], color=sp["p_col"], linewidth=4.2, solid_capstyle="butt", zorder=3)
        ax.text(-112.5, y_pos, sp["tag"], ha="left", va="center", fontsize=17.0, fontweight="bold", color=sp["p_col"], zorder=4)
        ax.text(-88.0, y_pos, sp["label"], ha="left", va="center", fontsize=18.0, fontweight="bold" if row_i < 6 else "normal",
                color=INK if row_i < 6 else SLATE, zorder=4)

        ax.plot([0, max_pts], [y_pos, y_pos], color=AXIS_C, linewidth=3.0, solid_capstyle="butt", zorder=2)
        ax.plot([0, 0], [y_pos - 0.17, y_pos + 0.17], color=SLATE, linewidth=1.8, zorder=3)
        ax.plot([max_pts, max_pts], [y_pos - 0.17, y_pos + 0.17], color=SLATE, linewidth=1.8, zorder=3)

        px_co = float(val_to_pts(sp, sp["val_co"]))
        px_pt = float(val_to_pts(sp, sp["val_pt"]))
        assert -1e-6 <= px_co <= max_pts + 1e-6 and -1e-6 <= px_pt <= max_pts + 1e-6
        co_xs.append(px_co); co_ys.append(y_pos)
        pt_xs.append(px_pt); pt_ys.append(y_pos)

        ax.scatter([px_co], [y_pos], color=COL_CO, marker="o", s=155, zorder=6, edgecolor=PAPER_ECRU, linewidth=1.9,
                   label=f"Zdrowy (SiCo13): {tp_co_sum:.0f} pkt → {p_co*100:.1f}%" if row_i == 0 else None)
        ax.scatter([px_pt], [y_pos], color=COL_PT, marker="D", s=145, zorder=6, edgecolor=PAPER_ECRU, linewidth=1.9,
                   label=f"Parkinson (SiPt07): {tp_pt_sum:.0f} pkt → {p_pt*100:.1f}%" if row_i == 0 else None)

    ax.plot(co_xs, co_ys, color=COL_CO, linestyle="--", linewidth=2.5, alpha=0.85, zorder=4)
    ax.plot(pt_xs, pt_ys, color=COL_PT, linestyle="-.", linewidth=2.5, alpha=0.85, zorder=4)
    ax.axhline(y_sep, color=AXIS_C, linewidth=1.2)

    ax.plot([0, 100], [y_tot_ax, y_tot_ax], color=INK, linewidth=2.6, solid_capstyle="butt")
    step_tp = 50
    for tpt in np.arange(np.ceil(tp_min / step_tp) * step_tp, np.floor(tp_max / step_tp) * step_tp + 1, step_tp):
        xt = tp_to_x(tpt)
        if 2 <= xt <= 98:
            ax.plot([xt, xt], [y_tot_ax, y_tot_ax + 0.19], color=INK, linewidth=1.7)
            ax.text(xt, y_tot_ax + 0.28, f"{tpt:.0f}", ha="center", va="bottom", fontsize=17.8, fontweight="bold", color=INK)
    ax.text(-3.5, y_tot_ax, "SUMA PUNKTÓW", ha="right", va="center", fontsize=18.0, fontweight="bold", color=INK)

    x_co_tot = float(np.clip(tp_to_x(tp_co_sum), 0.5, 99.5))
    x_pt_tot = float(np.clip(tp_to_x(tp_pt_sum), 0.5, 99.5))
    ax.annotate("", xy=(x_co_tot, y_prob_ax + 0.30), xytext=(x_co_tot, y_tot_ax - 0.06),
                arrowprops=dict(arrowstyle="-|>,head_width=0.44,head_length=0.52", color=COL_CO, lw=3.3))
    ax.annotate("", xy=(x_pt_tot, y_prob_ax + 0.30), xytext=(x_pt_tot, y_tot_ax - 0.06),
                arrowprops=dict(arrowstyle="-|>,head_width=0.44,head_length=0.52", color=COL_PT, lw=3.3))
    ax.scatter([x_co_tot], [y_tot_ax], color=COL_CO, marker="o", s=160, zorder=7, edgecolor=PAPER_ECRU, linewidth=1.9)
    ax.scatter([x_pt_tot], [y_tot_ax], color=COL_PT, marker="D", s=150, zorder=7, edgecolor=PAPER_ECRU, linewidth=1.9)

    cmap_risk = LinearSegmentedColormap.from_list("pd_risk_wada", [COL_CO, "#7CA49E", "#EFE6D0", "#D38F77", COL_PT])
    x_grid = np.linspace(0, 100, 400)
    tp_grid = tp_min + (x_grid / 100.0) * (tp_max - tp_min)
    p_grid = 1.0 / (1.0 + np.exp(-(intercept + sum_c_min + (s_max / 100.0) * tp_grid)))
    ax.imshow(p_grid[None, :], aspect="auto", cmap=cmap_risk, vmin=0.05, vmax=0.95,
              extent=[0, 100, y_prob_ax - 0.28, y_prob_ax + 0.28], alpha=0.92, zorder=2)
    ax.add_patch(mpatches.Rectangle((0, y_prob_ax - 0.28), 100, 0.56, fill=False, edgecolor=AXIS_C, linewidth=1.2, zorder=3))

    for pv in [0.05, 0.25, 0.50, 0.75, 0.95]:
        xp = tp_to_x(prob_to_tp(pv))
        if 0 <= xp <= 100:
            ax.plot([xp, xp], [y_prob_ax - 0.38, y_prob_ax + 0.28], color=INK, linewidth=2.6 if pv == 0.50 else 1.5, zorder=4)
            ax.text(xp, y_prob_ax - 0.48, f"{int(pv * 100)}%", ha="center", va="top",
                    fontsize=15.2 if pv == 0.50 else 14.4, fontweight="bold",
                    color=COL_PT if pv >= 0.75 else (COL_CO if pv <= 0.25 else INK))

    ax.text(-3.5, y_prob_ax, "RYZYKO $P(\\mathrm{PD})$", ha="right", va="center",
            fontsize=18.2, fontweight="bold", color=COL_PT)

    ax.legend(loc="upper center", bbox_to_anchor=(0.49, 1.095), ncol=2,
              fontsize=17.0, frameon=False, columnspacing=0.7, handletextpad=0.25)

    ax.set_xlim(-118.0, 107.0)
    ax.set_ylim(-1.68, y_pts_ax + 0.68)
    ax.axis("off")

    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("[B1 FIG 3 — 7-osiowy]", out_path)


def make_fig4_b1(artifacts: Dict[str, object], out_path: str):
    configure_wada_style()
    eval_res = artifacts["eval_results"]

    fig, ax = plt.subplots(figsize=(306 * MM_TO_IN, 78 * MM_TO_IN), dpi=SAVE_DPI)
    plt.subplots_adjust(left=0.072, right=0.996, top=0.978, bottom=0.215)

    fpr_lr, tpr_lr, _ = roc_curve(eval_res["LR_Nomogram_12Block"]["y_true"], eval_res["LR_Nomogram_12Block"]["oof_scores"])
    fpr_bs, tpr_bs, _ = roc_curve(eval_res["Baseline_Mech_LR"]["y_true"], eval_res["Baseline_Mech_LR"]["oof_scores"])
    fg = np.linspace(0, 1, 250)
    t_lr = np.interp(fg, fpr_lr, tpr_lr)
    t_bs = np.interp(fg, fpr_bs, tpr_bs)
    ax.fill_between(fg, t_bs, t_lr, where=(t_lr >= t_bs), color=COL_F1, alpha=0.17, zorder=1)

    ax.annotate(
        "≈ +10.7 pkt proc. AUC (DeLong $p = 0.002$)",
        xy=(0.19, 0.84), xytext=(0.49, 0.72),
        fontsize=18.4, fontweight="bold", color=COL_F1, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor=PAPER_ECRU, edgecolor="none", alpha=0.84),
        arrowprops=dict(arrowstyle="-|>,head_width=0.40,head_length=0.48", color=COL_F1, lw=2.3, connectionstyle="arc3,rad=-0.14")
    )

    auc_lr = eval_res["LR_Nomogram_12Block"]["cv5_AUC"]
    auc_svm = eval_res["SVM_RBF_DSP"]["cv5_AUC"]
    auc_bs = eval_res["Baseline_Mech_LR"]["cv5_AUC"]
    OCHRE_DK = "#9A6514"
    styles = [
        ("LR_Nomogram_12Block", f"Nomogram LR $L_2$ (AUC = {auc_lr:.3f})", COL_F1, "-", 4.0, 1.0, 4),
        ("SVM_RBF_DSP", f"SVM RBF 3 filary (AUC = {auc_svm:.3f})", OCHRE_DK, "-", 2.6, 0.90, 3),
        ("Baseline_Mech_LR", f"Biomechanika LR $L_2$, 6 cech (AUC = {auc_bs:.3f})", COL_BIO, ":", 3.4, 1.0, 3),
    ]
    for key, label, color, ls, lw, alp, zo in styles:
        res = eval_res[key]
        fpr, tpr, _ = roc_curve(res["y_true"], res["oof_scores"], pos_label=1)
        ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, alpha=alp, label=label, zorder=zo)

    ax.plot([0, 1], [0, 1], color=AXIS_C, linestyle="--", linewidth=1.2, alpha=0.75, zorder=0)
    ax.set_xlabel("Odsetek fałszywych alarmów (FPR)", fontsize=18.2, fontweight="bold", color=INK, labelpad=2)
    ax.set_ylabel("Czułość (TPR)", fontsize=18.2, fontweight="bold", color=INK, labelpad=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.tick_params(labelsize=16.8, colors=BODY)
    clean_ax(ax)
    ax.legend(loc="lower right", fontsize=18.2, frameon=False, handlelength=1.9)

    plt.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("[B1 FIG 4]", out_path)


def main():
    out_dir = SCRIPT_DIR.parent / "poster" / "img"
    os.makedirs(out_dir, exist_ok=True)
    res_dir = SCRIPT_DIR.parent / "results"

    df = pd.read_parquet(res_dir / "features_cache.parquet")
    with open(res_dir / "eval_artifacts.pkl", "rb") as f:
        artifacts = pickle.load(f)

    co_row, pt_row = pick_pair(df)
    make_fig1_b1(co_row, pt_row, str(out_dir / "poster_fig1_fourier_autocorr.png"))
    make_fig2_b1(df, artifacts, str(out_dir / "poster_fig2_biomarkers_kde.png"))
    make_fig3_b1(df, artifacts, co_row, pt_row, str(out_dir / "poster_fig3_hero_nomogram.png"))
    make_fig4_b1(artifacts, str(out_dir / "poster_fig4_roc_cm.png"))
    print("[GOTOWE] Wygenerowano 4 figury natywne B1 3-kolumnowe (300 DPI, Wada + PagellaX).")


if __name__ == "__main__":
    main()
