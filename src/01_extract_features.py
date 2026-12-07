import os
import re
import time
import math
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch, csd, coherence, stft, hilbert, butter, filtfilt
from scipy.spatial.distance import pdist
from scipy.stats import kurtosis as scipy_kurtosis

warnings.filterwarnings("ignore")

SAMPLING_RATE_HZ = 100.0
COLUMN_NAMES = [
    "Time",
    "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8",
    "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8",
    "Total_L", "Total_R",
]
SENSOR_FILE_REGEX = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)\.txt$")


def find_sensor_files(directory_path: Optional[str] = None) -> Tuple[str, List[str]]:
    script_dir = Path(__file__).resolve().parent
    cwd_dir = Path.cwd().resolve()
    search_roots: List[Path] = []
    if directory_path:
        search_roots.append(Path(directory_path).expanduser().resolve())
    search_roots.extend([
        script_dir.parent / "data" / "gait-in-parkinsons-disease-1.0.0",
        script_dir.parent / "data",
        cwd_dir / "data" / "gait-in-parkinsons-disease-1.0.0",
        cwd_dir / "data",
        cwd_dir / "gait-in-parkinsons-disease-1.0.0",
    ])
    seen = set()
    for root in search_roots:
        if root in seen or not root.is_dir():
            continue
        seen.add(root)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in ("results", "poster", "__pycache__", ".git", ".vscode")
            ]
            matched = sorted(
                os.path.join(dirpath, f) for f in filenames if SENSOR_FILE_REGEX.match(f)
            )
            if matched:
                return dirpath, matched
    raise FileNotFoundError("Nie znaleziono surowych plików .txt bazy PhysioNet.")


def parse_filename_metadata(filepath: str) -> Dict[str, object]:
    fname = Path(filepath).name
    m = SENSOR_FILE_REGEX.match(fname)
    if not m:
        raise ValueError(f"Nieprawidłowa nazwa pliku PhysioNet: {fname}")
    study_code, group_code, subj_num, walk_num = m.groups()
    return {
        "filepath": filepath,
        "filename": Path(filepath).stem,
        "study_code": study_code,
        "group_code": group_code,
        "group_label": "Control" if group_code == "Co" else "Parkinson's (PD)",
        "target": 0 if group_code == "Co" else 1,
        "subject_id": f"{study_code}{group_code}{subj_num}",
        "walk_number": int(walk_num),
    }


def load_gait_file(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=r"\s+", header=None, names=COLUMN_NAMES, engine="c")
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    return df


def symmetry_index(val_l: float, val_r: float) -> float:
    if np.isnan(val_l) or np.isnan(val_r):
        return np.nan
    denom = 0.5 * (abs(val_l) + abs(val_r))
    if denom < 1e-12:
        return np.nan
    return float(100.0 * abs(val_l - val_r) / denom)


def safe_ratio(a: float, b: float) -> float:
    if np.isnan(a) or np.isnan(b) or abs(b) < 1e-9:
        return np.nan
    return float(a / b)


def pair_stats(val_l: float, val_r: float) -> Tuple[float, float, float, float]:
    vals = [v for v in (val_l, val_r) if not np.isnan(v)]
    if not vals:
        return np.nan, np.nan, np.nan, np.nan
    return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals)), symmetry_index(val_l, val_r)


def shannon_entropy_prob(probs: np.ndarray, normalize: bool = True) -> float:
    p = np.asarray(probs, dtype=float)
    s = float(np.sum(p))
    if len(p) < 2 or s <= 1e-15:
        return np.nan
    p = p / s
    p_pos = p[p > 1e-15]
    h = float(-np.sum(p_pos * np.log(p_pos)))
    return float(h / math.log(len(p))) if normalize else h


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    sp, sq = float(np.sum(p)), float(np.sum(q))
    if len(p) != len(q) or sp <= 1e-15 or sq <= 1e-15:
        return np.nan
    pn = np.clip(p / sp, 0.0, 1.0)
    qn = np.clip(q / sq, 0.0, 1.0)
    m = 0.5 * (pn + qn)

    def kl(a, b):
        mask = (a > 1e-15) & (b > 1e-15)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(0.5 * kl(pn, m) + 0.5 * kl(qn, m))


def shannon_mi_and_cond(sig_a: np.ndarray, sig_b: np.ndarray, n_bins: int = 16) -> Tuple[float, float]:

    a = np.asarray(sig_a, dtype=float)
    b = np.asarray(sig_b, dtype=float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    sa, sb = float(np.std(a)), float(np.std(b))
    if n < 50 or sa < 1e-9 or sb < 1e-9:
        return np.nan, np.nan
    za = np.clip((a - np.mean(a)) / sa, -3.0, 3.0)
    zb = np.clip((b - np.mean(b)) / sb, -3.0, 3.0)
    h2d, _, _ = np.histogram2d(za, zb, bins=n_bins, range=[[-3.0, 3.0], [-3.0, 3.0]])
    pxy = h2d / (np.sum(h2d) + 1e-15)
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    hx = shannon_entropy_prob(px, normalize=False)
    hy = shannon_entropy_prob(py, normalize=False)
    hxy = shannon_entropy_prob(pxy.ravel(), normalize=False)
    if np.isnan(hx) or np.isnan(hy) or np.isnan(hxy) or hx * hy <= 1e-12:
        return np.nan, np.nan
    mi = max(0.0, hx + hy - hxy)
    cond = max(0.0, hxy - hx) / math.log(n_bins)
    return float(mi / math.sqrt(hx * hy)), float(cond)


def parabolic_peak_freq(freqs: np.ndarray, psd: np.ndarray, idx: int) -> float:
    if idx <= 0 or idx >= len(psd) - 1:
        return float(freqs[idx])
    y0 = math.log(max(float(psd[idx - 1]), 1e-20))
    y1 = math.log(max(float(psd[idx]), 1e-20))
    y2 = math.log(max(float(psd[idx + 1]), 1e-20))
    denom = (y0 - 2.0 * y1 + y2)
    if abs(denom) < 1e-12:
        return float(freqs[idx])
    delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return float(freqs[idx] + delta * float(freqs[1] - freqs[0]))


def compute_welch_psd(
    sig: np.ndarray, fs: float = 100.0, nperseg: int = 1024, nfft: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(sig, dtype=float) - np.mean(sig)
    nseg = min(nperseg, len(x))
    noverlap = int(0.75 * nseg)
    n_fft = max(nseg, nfft) if nfft is not None else nseg
    return welch(x, fs=fs, window="hann", nperseg=nseg, noverlap=noverlap, nfft=n_fft, detrend=False)


def extract_fourier_and_shannon_spectral(
    sigs: Dict[str, np.ndarray],
    sensors_l: np.ndarray,
    sensors_r: np.ndarray,
    fs: float = 100.0,
) -> Dict[str, float]:
    out: Dict[str, float] = {}

    def analyze_signal_psd(sig: np.ndarray) -> Dict[str, float]:
        dc_mean = float(np.mean(sig))
        f_hi, p_hi = compute_welch_psd(sig, fs=fs, nperseg=2048, nfft=8192)
        f_lo, p_lo = compute_welch_psd(sig, fs=fs, nperseg=512, nfft=512)
        df_hi = float(f_hi[1] - f_hi[0])
        df_lo = float(f_lo[1] - f_lo[0])

        b_hi = (f_hi >= 0.3) & (f_hi <= 15.0)
        p_hi_tot = float(np.sum(p_hi[b_hi])) + 1e-15

        b_lo = (f_lo >= 0.3) & (f_lo <= 25.0)
        f_lo_b, p_lo_b = f_lo[b_lo], p_lo[b_lo]
        p_lo_tot = float(np.sum(p_lo_b)) + 1e-15

        ac_rms = math.sqrt(max(0.0, float(np.sum(p_lo[f_lo >= 0.3]) * df_lo)))
        ac_dc = float(ac_rms / (abs(dc_mean) + 1e-9)) if abs(dc_mean) > 1e-3 else np.nan

        m_f0 = (f_hi >= 0.45) & (f_hi <= 1.60)
        if np.any(m_f0) and np.max(p_hi[m_f0]) > 0:
            idxs = np.where(m_f0)[0]
            pk_idx = int(idxs[np.argmax(p_hi[m_f0])])
            f0 = parabolic_peak_freq(f_hi, p_hi, pk_idx)
            pk_val = float(p_hi[pk_idx])
        else:
            f0, pk_val, pk_idx = np.nan, np.nan, -1

        peak_ratio = narrow_ratio = peak_bw = fwhm = np.nan
        hr = hnr_db = h2_h1 = h3_h1 = h4_h1 = h234_h1 = h1_dc = np.nan

        if not np.isnan(f0) and f0 > 0.3:
            peak_ratio = 100.0 * float(np.sum(p_hi[(f_hi >= max(0.3, f0 - 0.15)) & (f_hi <= f0 + 0.15)])) / p_hi_tot
            narrow_ratio = 100.0 * float(np.sum(p_hi[(f_hi >= max(0.3, f0 - 0.05)) & (f_hi <= f0 + 0.05)])) / p_hi_tot

            loc = (f_hi >= max(0.3, f0 - 0.25)) & (f_hi <= f0 + 0.25)
            pl, fl = p_hi[loc], f_hi[loc]
            if np.sum(pl) > 1e-15:
                fm = float(np.sum(fl * pl) / np.sum(pl))
                peak_bw = float(np.sqrt(np.sum(((fl - fm) ** 2) * pl) / np.sum(pl)))

            half_val = 0.5 * pk_val
            li = pk_idx
            while li > 0 and p_hi[li] > half_val and (f_hi[pk_idx] - f_hi[li]) < 0.4:
                li -= 1
            ri = pk_idx
            while ri < len(p_hi) - 1 and p_hi[ri] > half_val and (f_hi[ri] - f_hi[pk_idx]) < 0.4:
                ri += 1
            fwhm = float(f_hi[ri] - f_hi[li])

            even_s, odd_s = 0.0, 0.0
            harm_amps = {}
            harm_mask = np.zeros_like(f_hi, dtype=bool)
            for h in range(1, 11):
                hf = h * f0
                if hf > 14.5:
                    break
                win = (f_hi >= hf - 0.08) & (f_hi <= hf + 0.08)
                if h <= 8:
                    harm_mask |= (f_hi >= hf - 0.06) & (f_hi <= hf + 0.06)
                if np.any(win):
                    val_amp = math.sqrt(float(np.sum(p_hi[win]) * df_hi))
                    harm_amps[h] = val_amp
                    if h % 2 == 0:
                        even_s += val_amp
                    else:
                        odd_s += val_amp
            if odd_s > 1e-12:
                hr = float(even_s / odd_s)
            if 1 in harm_amps and harm_amps[1] > 1e-12:
                h2_h1 = float(harm_amps.get(2, np.nan) / harm_amps[1])
                h3_h1 = float(harm_amps.get(3, np.nan) / harm_amps[1])
                h4_h1 = float(harm_amps.get(4, np.nan) / harm_amps[1])
                h234_h1 = float((harm_amps.get(2, 0.0) + harm_amps.get(3, 0.0) + harm_amps.get(4, 0.0)) / harm_amps[1])
                if abs(dc_mean) > 1e-3:
                    h1_dc = float(harm_amps[1] / abs(dc_mean))
            p_harm = float(np.sum(p_hi[b_hi & harm_mask]))
            p_noise = float(np.sum(p_hi[b_hi & (~harm_mask)])) + 1e-15
            if p_harm > 1e-15:
                hnr_db = float(10.0 * np.log10(p_harm / p_noise))

        centroid = float(np.sum(f_lo_b * p_lo_b) / p_lo_tot)
        bandwidth = float(np.sqrt(np.sum(((f_lo_b - centroid) ** 2) * p_lo_b) / p_lo_tot))
        cumsum = np.cumsum(p_lo_b) / p_lo_tot
        roll85 = float(f_lo_b[min(len(f_lo_b) - 1, int(np.searchsorted(cumsum, 0.85)))])
        roll95 = float(f_lo_b[min(len(f_lo_b) - 1, int(np.searchsorted(cumsum, 0.95)))])

        sm = (f_lo >= 0.5) & (f_lo <= 15.0) & (p_lo > 1e-15)
        spec_slope = float(-np.polyfit(np.log10(f_lo[sm]), np.log10(p_lo[sm]), 1)[0]) if np.sum(sm) >= 8 else np.nan
        p_pos = np.maximum(p_lo_b, 1e-15)
        flatness = float(np.exp(np.mean(np.log(p_pos))) / (np.mean(p_pos) + 1e-15))
        spec_kurt = float(scipy_kurtosis(p_lo_b, fisher=True))

        p_b1 = float(np.sum(p_lo[(f_lo >= 0.3) & (f_lo < 2.5)]))
        p_b2 = float(np.sum(p_lo[(f_lo >= 2.5) & (f_lo < 6.0)]))
        p_b3 = float(np.sum(p_lo[(f_lo >= 6.0) & (f_lo < 15.0)]))

        p_loco = float(np.sum(p_lo[(f_lo >= 0.5) & (f_lo < 3.0)]))
        p_freeze = float(np.sum(p_lo[(f_lo >= 3.0) & (f_lo <= 8.0)]))
        p_impact = float(np.sum(p_lo[(f_lo >= 5.0) & (f_lo <= 15.0)]))
        freeze_idx = 100.0 * p_freeze / (p_loco + 1e-15)
        high_to_low = float(p_impact / (p_loco + 1e-15))

        sh_all = shannon_entropy_prob(p_lo[(f_lo >= 0.3) & (f_lo <= 15.0)], normalize=True)
        sh_loco = shannon_entropy_prob(p_lo[(f_lo >= 0.3) & (f_lo <= 3.0)], normalize=True)
        sh_mid = shannon_entropy_prob(p_lo[(f_lo >= 3.0) & (f_lo <= 8.0)], normalize=True)
        sh_high = shannon_entropy_prob(p_lo[(f_lo >= 8.0) & (f_lo <= 20.0)], normalize=True)

        band_edges = [0.3, 1.5, 3.0, 6.0, 12.0, 25.0]
        band_es = np.array([
            float(np.sum(p_lo[(f_lo >= band_edges[k]) & (f_lo < band_edges[k + 1])]))
            for k in range(len(band_edges) - 1)
        ])
        sh_multiband = shannon_entropy_prob(band_es, normalize=True)

        return {
            "f0": f0, "peak_ratio": peak_ratio, "narrow_ratio": narrow_ratio,
            "peak_bw": peak_bw, "fwhm": fwhm, "hr": hr, "hnr_db": hnr_db,
            "h2_h1": h2_h1, "h3_h1": h3_h1, "h4_h1": h4_h1, "h234_h1": h234_h1, "h1_dc": h1_dc,
            "ac_dc": ac_dc, "centroid": centroid, "bandwidth": bandwidth,
            "roll85": roll85, "roll95": roll95, "spec_slope": spec_slope,
            "flatness": flatness, "spec_kurt": spec_kurt,
            "band_low_pct": 100.0 * p_b1 / p_lo_tot,
            "band_mid_pct": 100.0 * p_b2 / p_lo_tot,
            "band_high_pct": 100.0 * p_b3 / p_lo_tot,
            "freeze_idx": freeze_idx, "high_to_low": high_to_low,
            "sh_all": sh_all, "sh_loco": sh_loco, "sh_mid": sh_mid,
            "sh_high": sh_high, "sh_multiband": sh_multiband,
            "psd_lo_band": p_lo_b,
        }

    r_l, r_r = analyze_signal_psd(sigs["L"]), analyze_signal_psd(sigs["R"])
    r_net, r_diff = analyze_signal_psd(sigs["Net"]), analyze_signal_psd(sigs["Diff"])
    r_hl, r_hr = analyze_signal_psd(sigs["Heel_L"]), analyze_signal_psd(sigs["Heel_R"])
    r_ml, r_mr = analyze_signal_psd(sigs["Mid_L"]), analyze_signal_psd(sigs["Mid_R"])
    r_fl, r_fr = analyze_signal_psd(sigs["Fore_L"]), analyze_signal_psd(sigs["Fore_R"])
    r_tl, r_tr = analyze_signal_psd(sigs["Toe_L"]), analyze_signal_psd(sigs["Toe_R"])
    r_rhl, r_rhr = analyze_signal_psd(sigs["RearHeel_L"]), analyze_signal_psd(sigs["RearHeel_R"])
    r_dl, r_dr = analyze_signal_psd(sigs["dL"]), analyze_signal_psd(sigs["dR"])
    r_dnet = analyze_signal_psd(sigs["dNet"])

    f0_mean = float(np.nanmean([r_l["f0"], r_r["f0"]]))

    bilateral_hr = net_h2_h1 = net_h4_h2 = net_h2_dc = net_hnr_db = np.nan
    if not np.isnan(f0_mean) and f0_mean > 0.3:
        f_n, p_n = compute_welch_psd(sigs["Net"], fs=fs, nperseg=2048, nfft=8192)
        df_n = float(f_n[1] - f_n[0])
        b_n = (f_n >= 0.3) & (f_n <= 15.0)
        even_s, odd_s = 0.0, 0.0
        ha = {}
        hmask = np.zeros_like(f_n, dtype=bool)
        for h in range(1, 11):
            hf = h * f0_mean
            if hf > 14.5:
                break
            win = (f_n >= hf - 0.09) & (f_n <= hf + 0.09)
            if h <= 8:
                hmask |= (f_n >= hf - 0.06) & (f_n <= hf + 0.06)
            if np.any(win):
                va = math.sqrt(float(np.sum(p_n[win]) * df_n))
                ha[h] = va
                if h % 2 == 0:
                    even_s += va
                else:
                    odd_s += va
        if odd_s > 1e-12:
            bilateral_hr = float(even_s / odd_s)
        if 1 in ha and 2 in ha and ha[1] > 1e-12:
            net_h2_h1 = float(ha[2] / ha[1])
        if 2 in ha and 4 in ha and ha[2] > 1e-12:
            net_h4_h2 = float(ha[4] / ha[2])
        dc_net = float(np.mean(sigs["Net"]))
        if 2 in ha and dc_net > 1e-3:
            net_h2_dc = float(ha[2] / dc_net)
        ph = float(np.sum(p_n[b_n & hmask]))
        pn = float(np.sum(p_n[b_n & (~hmask)])) + 1e-15
        if ph > 1e-15:
            net_hnr_db = float(10.0 * np.log10(ph / pn))

    def analyze_8ch(sens_mat: np.ndarray) -> Dict[str, object]:
        energies = np.zeros(8)
        ac_dcs = np.zeros(8)
        sh_specs = np.zeros(8)
        sh_harm = np.zeros(8)
        sh_mb = np.zeros(8)
        bw_arr = np.zeros(8)
        roll85_arr = np.zeros(8)
        cent_arr = np.zeros(8)
        h234_arr = np.full(8, np.nan)
        psds = []
        band_edges = [0.3, 1.5, 3.0, 6.0, 12.0, 25.0]
        for k in range(8):
            col = sens_mat[:, k]
            fk, pk = compute_welch_psd(col, fs=fs, nperseg=512, nfft=512)
            dfk = float(fk[1] - fk[0])
            bm = (fk >= 0.3) & (fk <= 25.0)
            fb, pb = fk[bm], pk[bm]
            ptot = float(np.sum(pb)) + 1e-15
            energies[k] = ptot
            dc = float(np.mean(col))
            ac_rms = math.sqrt(max(0.0, float(np.sum(pk[fk >= 0.3]) * dfk)))
            ac_dcs[k] = float(ac_rms / (abs(dc) + 1e-9)) if abs(dc) > 1e-3 else np.nan
            sh_specs[k] = shannon_entropy_prob(pk[(fk >= 0.3) & (fk <= 15.0)], normalize=True)
            sh_harm[k] = shannon_entropy_prob(pk[(fk >= 1.5) & (fk <= 15.0)], normalize=True)
            bes = np.array([float(np.sum(pk[(fk >= band_edges[b]) & (fk < band_edges[b + 1])])) for b in range(5)])
            sh_mb[k] = shannon_entropy_prob(bes, normalize=True)
            c_k = float(np.sum(fb * pb) / ptot)
            cent_arr[k] = c_k
            bw_arr[k] = float(np.sqrt(np.sum(((fb - c_k) ** 2) * pb) / ptot))
            csum = np.cumsum(pb) / ptot
            roll85_arr[k] = float(fb[min(len(fb) - 1, int(np.searchsorted(csum, 0.85)))])
            if not np.isnan(f0_mean) and f0_mean > 0.3:
                w1 = (fk >= f0_mean - 0.15) & (fk <= f0_mean + 0.15)
                w234 = (fk >= 1.7 * f0_mean) & (fk <= 4.5 * f0_mean)
                e1 = float(np.sum(pk[w1]))
                if e1 > 1e-15:
                    h234_arr[k] = float(np.sum(pk[w234]) / e1)
            psds.append(pb)
        return {
            "energies": energies, "ac_dcs": ac_dcs, "sh_specs": sh_specs,
            "sh_harm": sh_harm, "sh_mb": sh_mb, "bw": bw_arr, "roll85": roll85_arr,
            "cent": cent_arr, "h234": h234_arr, "psds": psds,
        }

    c8_l, c8_r = analyze_8ch(sensors_l), analyze_8ch(sensors_r)
    p8_l = c8_l["energies"] / (float(np.sum(c8_l["energies"])) + 1e-15)
    p8_r = c8_r["energies"] / (float(np.sum(c8_r["energies"])) + 1e-15)

    def stats_16(arr_l: np.ndarray, arr_r: np.ndarray):
        both = np.concatenate([arr_l, arr_r])
        valid = np.sort(both[~np.isnan(both)])
        if len(valid) < 3:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        return float(np.mean(valid)), float(valid[0]), float(valid[1]), float(valid[-1]), float(np.std(valid, ddof=1))

    sh16_mean, sh16_min, sh16_2ndmin, sh16_max, sh16_std = stats_16(c8_l["sh_specs"], c8_r["sh_specs"])
    shh16_mean, shh16_min, shh16_2ndmin, shh16_max, _ = stats_16(c8_l["sh_harm"], c8_r["sh_harm"])
    shmb16_mean, shmb16_min, shmb16_2ndmin, shmb16_max, _ = stats_16(c8_l["sh_mb"], c8_r["sh_mb"])
    acdc16_mean, acdc16_min, acdc16_2ndmin, acdc16_max, acdc16_std = stats_16(c8_l["ac_dcs"], c8_r["ac_dcs"])
    bw16_mean, bw16_min, bw16_2ndmin, bw16_max, _ = stats_16(c8_l["bw"], c8_r["bw"])
    roll16_mean, roll16_min, roll16_2ndmin, roll16_max, _ = stats_16(c8_l["roll85"], c8_r["roll85"])
    cent16_mean, cent16_min, cent16_2ndmin, cent16_max, _ = stats_16(c8_l["cent"], c8_r["cent"])
    h234_16_mean, h234_16_min, h234_16_2ndmin, h234_16_max, _ = stats_16(c8_l["h234"], c8_r["h234"])

    sh_min_to_max = safe_ratio(sh16_min, sh16_max)
    sh_2nd_to_max = safe_ratio(sh16_2ndmin, sh16_max)
    shmb_min_to_max = safe_ratio(shmb16_min, shmb16_max)
    roll_min_to_max = safe_ratio(roll16_2ndmin, roll16_max)
    acdc_min_to_max = safe_ratio(acdc16_2ndmin, acdc16_max)
    h234_min_to_max = safe_ratio(h234_16_2ndmin, h234_16_max)

    heel_frac_l, heel_frac_r = float(np.sum(p8_l[0:3])), float(np.sum(p8_r[0:3]))
    mid_frac_l, mid_frac_r = float(np.sum(p8_l[3:5])), float(np.sum(p8_r[3:5]))
    fore_frac_l, fore_frac_r = float(np.sum(p8_l[5:8])), float(np.sum(p8_r[5:8]))
    med_lat_l = float((p8_l[2] + p8_l[4] + p8_l[6]) / (p8_l[1] + p8_l[3] + p8_l[5] + 1e-9))
    med_lat_r = float((p8_r[2] + p8_r[4] + p8_r[6]) / (p8_r[1] + p8_r[3] + p8_r[5] + 1e-9))

    sh_spatial_l, sh_spatial_r = shannon_entropy_prob(p8_l, True), shannon_entropy_prob(p8_r, True)
    jsd_lr_8ch = jensen_shannon_divergence(p8_l, p8_r)
    jsd_lr_psd = jensen_shannon_divergence(r_l["psd_lo_band"], r_r["psd_lo_band"])
    jsd_lr_heel_psd = jensen_shannon_divergence(r_hl["psd_lo_band"], r_hr["psd_lo_band"])
    jsd_lr_mid_psd = jensen_shannon_divergence(r_ml["psd_lo_band"], r_mr["psd_lo_band"])
    jsd_lr_fore_psd = jensen_shannon_divergence(r_fl["psd_lo_band"], r_fr["psd_lo_band"])
    jsd_lr_8ch_psds = [jensen_shannon_divergence(c8_l["psds"][k], c8_r["psds"][k]) for k in range(8)]
    jsd_hf_l = jensen_shannon_divergence(r_hl["psd_lo_band"], r_fl["psd_lo_band"])
    jsd_hf_r = jensen_shannon_divergence(r_hr["psd_lo_band"], r_fr["psd_lo_band"])
    jsd_hm_l = jensen_shannon_divergence(r_hl["psd_lo_band"], r_ml["psd_lo_band"])
    jsd_hm_r = jensen_shannon_divergence(r_hr["psd_lo_band"], r_mr["psd_lo_band"])
    jsd_mf_l = jensen_shannon_divergence(r_ml["psd_lo_band"], r_fl["psd_lo_band"])
    jsd_mf_r = jensen_shannon_divergence(r_mr["psd_lo_band"], r_fr["psd_lo_band"])
    jsd_ht_l = jensen_shannon_divergence(r_rhl["psd_lo_band"], r_tl["psd_lo_band"])
    jsd_ht_r = jensen_shannon_divergence(r_rhr["psd_lo_band"], r_tr["psd_lo_band"])

    def pair_jsd(i, j):
        jl = jensen_shannon_divergence(c8_l["psds"][i], c8_l["psds"][j])
        jr = jensen_shannon_divergence(c8_r["psds"][i], c8_r["psds"][j])
        return float(np.nanmean([jl, jr])), float(np.nanmax([jl, jr]))

    jsd_s1s4_m, jsd_s1s4_max = pair_jsd(0, 3)
    jsd_s1s5_m, jsd_s1s5_max = pair_jsd(0, 4)
    jsd_s4s6_m, _ = pair_jsd(3, 5)
    jsd_s5s7_m, _ = pair_jsd(4, 6)
    jsd_s4s5_m, _ = pair_jsd(3, 4)

    def coh_and_phase(a: np.ndarray, b: np.ndarray, target_f: float):
        if np.isnan(target_f) or len(a) < 512:
            return np.nan, np.nan, np.nan
        nseg = min(512, len(a) // 2)
        fc, cxy = coherence(a, b, fs=fs, nperseg=nseg, noverlap=nseg // 2)
        _, pxy = csd(a, b, fs=fs, nperseg=nseg, noverlap=nseg // 2)
        w1 = (fc >= target_f - 0.15) & (fc <= target_f + 0.15)
        wloc = (fc >= 0.5) & (fc <= 5.0)
        if np.any(w1):
            ir = int(np.argmax(cxy[w1]))
            coh_val, phase_rad = float(cxy[w1][ir]), float(np.angle(pxy[w1][ir]))
        else:
            coh_val, phase_rad = np.nan, np.nan
        coh_loc = float(np.mean(cxy[wloc])) if np.any(wloc) else np.nan
        return coh_val, phase_rad, coh_loc

    coh_lr_f0, phase_lr_f0, coh_lr_loco = coh_and_phase(sigs["L"], sigs["R"], f0_mean)
    coh_lr_2f0, _, _ = coh_and_phase(sigs["L"], sigs["R"], 2.0 * f0_mean if not np.isnan(f0_mean) else np.nan)
    coh_hlr_f0, _, _ = coh_and_phase(sigs["Heel_L"], sigs["Heel_R"], f0_mean)
    coh_mlr_f0, _, _ = coh_and_phase(sigs["Mid_L"], sigs["Mid_R"], f0_mean)
    coh_flr_f0, _, _ = coh_and_phase(sigs["Fore_L"], sigs["Fore_R"], f0_mean)
    coh_8ch_lr = [coh_and_phase(sensors_l[:, k], sensors_r[:, k], f0_mean)[0] for k in range(8)]

    phase_lr_dev = float(abs(abs(phase_lr_f0) - math.pi)) if not np.isnan(phase_lr_f0) else np.nan
    coh_hfl, ph_hfl, _ = coh_and_phase(sigs["Heel_L"], sigs["Fore_L"], f0_mean)
    coh_hfr, ph_hfr, _ = coh_and_phase(sigs["Heel_R"], sigs["Fore_R"], f0_mean)
    _, ph_htl, _ = coh_and_phase(sigs["RearHeel_L"], sigs["Toe_L"], f0_mean)
    _, ph_htr, _ = coh_and_phase(sigs["RearHeel_R"], sigs["Toe_R"], f0_mean)
    _, ph_hml, _ = coh_and_phase(sigs["Heel_L"], sigs["Mid_L"], f0_mean)
    _, ph_hmr, _ = coh_and_phase(sigs["Heel_R"], sigs["Mid_R"], f0_mean)
    _, ph_mfl, _ = coh_and_phase(sigs["Mid_L"], sigs["Fore_L"], f0_mean)
    _, ph_mfr, _ = coh_and_phase(sigs["Mid_R"], sigs["Fore_R"], f0_mean)

    def compute_stft_stats(sig: np.ndarray, ref_f0: float) -> Dict[str, float]:
        x = sig - np.mean(sig)
        nperseg = min(800, len(x))
        noverlap = int(0.75 * nperseg)
        f_s, _, Zxx = stft(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, nfft=2048, boundary=None, padded=False)
        S = np.abs(Zxx) ** 2
        n_frames = S.shape[1]
        if n_frames < 3:
            return {k: np.nan for k in ["f0_cv", "f0_iqr", "flux_mean", "flux_std", "jsd_flux_mean",
                                         "jsd_flux_std", "sh_mean", "sh_std", "sh_p90", "sh_cv",
                                         "harm_cv", "cent_std", "plv_12"]}
        b_all = (f_s >= 0.3) & (f_s <= 15.0)
        b_f0 = (f_s >= 0.45) & (f_s <= 1.60)
        f_all, S_all, S_f0, f0_grid = f_s[b_all], S[b_all, :], S[b_f0, :], f_s[b_f0]
        P_all = S_all / (np.sum(S_all, axis=0, keepdims=True) + 1e-15)

        f0_series = np.zeros(n_frames)
        sh_series = np.zeros(n_frames)
        harm_series = np.zeros(n_frames)
        cent_series = np.zeros(n_frames)
        for t_i in range(n_frames):
            pk_local = int(np.argmax(S_f0[:, t_i]))
            f0_t = parabolic_peak_freq(f0_grid, S_f0[:, t_i], pk_local)
            f0_series[t_i] = f0_t
            sh_series[t_i] = shannon_entropy_prob(P_all[:, t_i], normalize=True)
            cent_series[t_i] = float(np.sum(f_all * P_all[:, t_i]))
            hm = (f_all >= max(0.3, f0_t - 0.15)) & (f_all <= f0_t + 0.15)
            harm_series[t_i] = float(np.sum(P_all[hm, t_i]))

        plv_12 = np.nan
        if not np.isnan(ref_f0) and ref_f0 > 0.3:
            i1 = int(np.argmin(np.abs(f_s - ref_f0)))
            i2 = int(np.argmin(np.abs(f_s - 2.0 * ref_f0)))
            plv_12 = float(np.abs(np.mean(np.exp(1j * (np.angle(Zxx[i2, :]) - 2.0 * np.angle(Zxx[i1, :]))))))

        l2_flux = np.sqrt(np.sum(np.diff(P_all, axis=1) ** 2, axis=0))
        jsd_flux = np.array([jensen_shannon_divergence(P_all[:, i], P_all[:, i + 1]) for i in range(n_frames - 1)])
        f0_med = float(np.median(f0_series))
        return {
            "f0_cv": float(100.0 * np.std(f0_series, ddof=1) / (f0_med + 1e-9)),
            "f0_iqr": float(np.percentile(f0_series, 75) - np.percentile(f0_series, 25)),
            "flux_mean": float(np.mean(l2_flux)), "flux_std": float(np.std(l2_flux, ddof=1)),
            "jsd_flux_mean": float(np.nanmean(jsd_flux)), "jsd_flux_std": float(np.nanstd(jsd_flux, ddof=1)),
            "sh_mean": float(np.nanmean(sh_series)), "sh_std": float(np.nanstd(sh_series, ddof=1)),
            "sh_p90": float(np.nanpercentile(sh_series, 90)),
            "sh_cv": float(100.0 * np.nanstd(sh_series, ddof=1) / (np.nanmean(sh_series) + 1e-9)),
            "harm_cv": float(100.0 * np.std(harm_series, ddof=1) / (np.mean(harm_series) + 1e-9)),
            "cent_std": float(np.std(cent_series, ddof=1)), "plv_12": plv_12,
        }

    stft_l, stft_r = compute_stft_stats(sigs["L"], f0_mean), compute_stft_stats(sigs["R"], f0_mean)
    stft_net = compute_stft_stats(sigs["Net"], f0_mean)
    stft_ml, stft_mr = compute_stft_stats(sigs["Mid_L"], f0_mean), compute_stft_stats(sigs["Mid_R"], f0_mean)
    stft_hl, stft_hr = compute_stft_stats(sigs["Heel_L"], f0_mean), compute_stft_stats(sigs["Heel_R"], f0_mean)
    stft_fl, stft_fr = compute_stft_stats(sigs["Fore_L"], f0_mean), compute_stft_stats(sigs["Fore_R"], f0_mean)

    acdc_u_m, acdc_u_min, _, acdc_u_si = pair_stats(r_l["ac_dc"], r_r["ac_dc"])
    acdc_h_m, acdc_h_min, _, acdc_h_si = pair_stats(r_hl["ac_dc"], r_hr["ac_dc"])
    acdc_m_m, acdc_m_min, _, acdc_m_si = pair_stats(r_ml["ac_dc"], r_mr["ac_dc"])
    acdc_f_m, acdc_f_min, _, acdc_f_si = pair_stats(r_fl["ac_dc"], r_fr["ac_dc"])
    acdc_t_m, acdc_t_min, _, _ = pair_stats(r_tl["ac_dc"], r_tr["ac_dc"])
    acdc_rh_m, acdc_rh_min, _, _ = pair_stats(r_rhl["ac_dc"], r_rhr["ac_dc"])

    sh_u_m, _, sh_u_max, sh_u_si = pair_stats(r_l["sh_all"], r_r["sh_all"])
    sh_h_m, sh_h_min, _, sh_h_si = pair_stats(r_hl["sh_all"], r_hr["sh_all"])
    sh_m_m, sh_m_min, _, sh_m_si = pair_stats(r_ml["sh_all"], r_mr["sh_all"])
    sh_f_m, sh_f_min, _, sh_f_si = pair_stats(r_fl["sh_all"], r_fr["sh_all"])
    sh_t_m, _, _, _ = pair_stats(r_tl["sh_all"], r_tr["sh_all"])

    ratio_fh_l, ratio_fh_r = float(fore_frac_l / (heel_frac_l + 1e-9)), float(fore_frac_r / (heel_frac_r + 1e-9))
    ratio_mh_l, ratio_mh_r = float(mid_frac_l / (heel_frac_l + 1e-9)), float(mid_frac_r / (heel_frac_r + 1e-9))

    out.update({
        "fft_f0_Hz": f0_mean,
        "fft_peak_power_ratio_pct": float(np.nanmean([r_l["peak_ratio"], r_r["peak_ratio"]])),
        "fft_narrow_power_pct": float(np.nanmean([r_l["narrow_ratio"], r_r["narrow_ratio"]])),
        "fft_narrow_power_si_pct": symmetry_index(r_l["narrow_ratio"], r_r["narrow_ratio"]),
        "fft_peak_bw_Hz": float(np.nanmean([r_l["peak_bw"], r_r["peak_bw"]])),
        "fft_fwhm_Hz": float(np.nanmean([r_l["fwhm"], r_r["fwhm"]])),
        "fft_hr_unilateral": float(np.nanmean([r_l["hr"], r_r["hr"]])),
        "fft_hr_uni_min": float(np.nanmin([r_l["hr"], r_r["hr"]])),
        "fft_hr_si_pct": symmetry_index(r_l["hr"], r_r["hr"]),
        "fft_hr_bilateral": bilateral_hr,
        "fft_net_h2_to_h1": net_h2_h1,
        "fft_net_h4_to_h2": net_h4_h2,
        "fft_uni_h2_to_h1": float(np.nanmean([r_l["h2_h1"], r_r["h2_h1"]])),
        "fft_uni_h3_to_h1": float(np.nanmean([r_l["h3_h1"], r_r["h3_h1"]])),
        "fft_uni_h4_to_h1": float(np.nanmean([r_l["h4_h1"], r_r["h4_h1"]])),
        "fft_mid_h234_to_h1": float(np.nanmean([r_ml["h234_h1"], r_mr["h234_h1"]])),
        "fft_mid_h234_min": float(np.nanmin([r_ml["h234_h1"], r_mr["h234_h1"]])),
        "fft_8ch_h234_mean": h234_16_mean,
        "fft_8ch_h234_min": h234_16_min,
        "fft_8ch_h234_2ndmin": h234_16_2ndmin,
        "fft_8ch_h234_min_to_max": h234_min_to_max,
        "fft_h1_dc_uni": float(np.nanmean([r_l["h1_dc"], r_r["h1_dc"]])),
        "fft_h1_dc_uni_min": float(np.nanmin([r_l["h1_dc"], r_r["h1_dc"]])),
        "fft_h2_dc_net": net_h2_dc,
        "fft_ac_dc_net": r_net["ac_dc"],
        "fft_ac_dc_uni": acdc_u_m,
        "fft_ac_dc_uni_min": acdc_u_min,
        "fft_ac_dc_uni_si": acdc_u_si,
        "fft_ac_dc_heel": acdc_h_m,
        "fft_ac_dc_heel_min": acdc_h_min,
        "fft_ac_dc_heel_si": acdc_h_si,
        "fft_ac_dc_mid": acdc_m_m,
        "fft_ac_dc_mid_min": acdc_m_min,
        "fft_ac_dc_mid_si": acdc_m_si,
        "fft_ac_dc_mid_to_heel": safe_ratio(acdc_m_m, acdc_h_m),
        "fft_ac_dc_mid_to_uni": safe_ratio(acdc_m_m, acdc_u_m),
        "fft_ac_dc_fore": acdc_f_m,
        "fft_ac_dc_fore_min": acdc_f_min,
        "fft_ac_dc_fore_si": acdc_f_si,
        "fft_ac_dc_toe": acdc_t_m,
        "fft_ac_dc_toe_min": acdc_t_min,
        "fft_ac_dc_rearheel": acdc_rh_m,
        "fft_ac_dc_rearheel_min": acdc_rh_min,
        "fft_ac_dc_8ch_mean": acdc16_mean,
        "fft_ac_dc_8ch_min": acdc16_min,
        "fft_ac_dc_8ch_2ndmin": acdc16_2ndmin,
        "fft_ac_dc_8ch_min_to_max": acdc_min_to_max,
        "fft_ac_dc_8ch_std": acdc16_std,
        "fft_ac_dc_s4_latmid": float(np.nanmean([c8_l["ac_dcs"][3], c8_r["ac_dcs"][3]])),
        "fft_ac_dc_s5_medmid": float(np.nanmean([c8_l["ac_dcs"][4], c8_r["ac_dcs"][4]])),
        "fft_ac_dc_s4_min": float(np.nanmin([c8_l["ac_dcs"][3], c8_r["ac_dcs"][3]])),
        "fft_ac_dc_s5_min": float(np.nanmin([c8_l["ac_dcs"][4], c8_r["ac_dcs"][4]])),
        "fft_ac_dc_s6_min": float(np.nanmin([c8_l["ac_dcs"][5], c8_r["ac_dcs"][5]])),
        "fft_ac_dc_s7_min": float(np.nanmin([c8_l["ac_dcs"][6], c8_r["ac_dcs"][6]])),
        "fft_hnr_uni_dB": float(np.nanmean([r_l["hnr_db"], r_r["hnr_db"]])),
        "fft_hnr_uni_min_dB": float(np.nanmin([r_l["hnr_db"], r_r["hnr_db"]])),
        "fft_hnr_net_dB": net_hnr_db,
        "fft_hnr_heel_dB": float(np.nanmean([r_hl["hnr_db"], r_hr["hnr_db"]])),
        "fft_hnr_mid_dB": float(np.nanmean([r_ml["hnr_db"], r_mr["hnr_db"]])),
        "fft_hnr_fore_dB": float(np.nanmean([r_fl["hnr_db"], r_fr["hnr_db"]])),
        "fft_centroid_uni_Hz": float(np.nanmean([r_l["centroid"], r_r["centroid"]])),
        "fft_centroid_net_Hz": r_net["centroid"],
        "fft_centroid_heel_Hz": float(np.nanmean([r_hl["centroid"], r_hr["centroid"]])),
        "fft_centroid_mid_Hz": float(np.nanmean([r_ml["centroid"], r_mr["centroid"]])),
        "fft_centroid_fore_Hz": float(np.nanmean([r_fl["centroid"], r_fr["centroid"]])),
        "fft_centroid_8ch_min_Hz": cent16_min,
        "fft_centroid_8ch_2ndmin_Hz": cent16_2ndmin,
        "fft_centroid_si_pct": symmetry_index(r_l["centroid"], r_r["centroid"]),
        "fft_bandwidth_uni_Hz": float(np.nanmean([r_l["bandwidth"], r_r["bandwidth"]])),
        "fft_bandwidth_net_Hz": r_net["bandwidth"],
        "fft_bandwidth_8ch_min_Hz": bw16_min,
        "fft_bandwidth_8ch_2ndmin_Hz": bw16_2ndmin,
        "fft_rolloff85_uni_Hz": float(np.nanmean([r_l["roll85"], r_r["roll85"]])),
        "fft_rolloff95_uni_Hz": float(np.nanmean([r_l["roll95"], r_r["roll95"]])),
        "fft_rolloff85_heel_Hz": float(np.nanmean([r_hl["roll85"], r_hr["roll85"]])),
        "fft_rolloff85_mid_Hz": float(np.nanmean([r_ml["roll85"], r_mr["roll85"]])),
        "fft_rolloff85_mid_to_heel": safe_ratio(
            float(np.nanmean([r_ml["roll85"], r_mr["roll85"]])),
            float(np.nanmean([r_hl["roll85"], r_hr["roll85"]])),
        ),
        "fft_rolloff85_8ch_min_Hz": roll16_min,
        "fft_rolloff85_8ch_2ndmin_Hz": roll16_2ndmin,
        "fft_rolloff85_8ch_min_to_max": roll_min_to_max,
        "fft_rolloff85_net_Hz": r_net["roll85"],
        "fft_slope_uni": float(np.nanmean([r_l["spec_slope"], r_r["spec_slope"]])),
        "fft_slope_net": r_net["spec_slope"],
        "fft_slope_heel": float(np.nanmean([r_hl["spec_slope"], r_hr["spec_slope"]])),
        "fft_slope_mid": float(np.nanmean([r_ml["spec_slope"], r_mr["spec_slope"]])),
        "fft_flatness_uni": float(np.nanmean([r_l["flatness"], r_r["flatness"]])),
        "fft_flatness_net": r_net["flatness"],
        "fft_flatness_mid": float(np.nanmean([r_ml["flatness"], r_mr["flatness"]])),
        "fft_spec_kurt_uni": float(np.nanmean([r_l["spec_kurt"], r_r["spec_kurt"]])),
        "fft_band_low_pct": float(np.nanmean([r_l["band_low_pct"], r_r["band_low_pct"]])),
        "fft_band_mid_pct": float(np.nanmean([r_l["band_mid_pct"], r_r["band_mid_pct"]])),
        "fft_band_high_pct": float(np.nanmean([r_l["band_high_pct"], r_r["band_high_pct"]])),
        "fft_freeze_tremor_idx_pct": float(np.nanmean([r_l["freeze_idx"], r_r["freeze_idx"]])),
        "fft_high_to_low_heel": float(np.nanmean([r_hl["high_to_low"], r_hr["high_to_low"]])),
        "fft_high_to_low_net": r_net["high_to_low"],
        "fft_deriv_centroid_Hz": float(np.nanmean([r_dl["centroid"], r_dr["centroid"]])),
        "fft_deriv_net_centroid_Hz": r_dnet["centroid"],
        "fft_parseval_heel_frac": float(0.5 * (heel_frac_l + heel_frac_r)),
        "fft_parseval_heel_frac_min": float(min(heel_frac_l, heel_frac_r)),
        "fft_parseval_mid_frac": float(0.5 * (mid_frac_l + mid_frac_r)),
        "fft_parseval_mid_frac_max": float(max(mid_frac_l, mid_frac_r)),
        "fft_parseval_fore_frac": float(0.5 * (fore_frac_l + fore_frac_r)),
        "fft_parseval_rearheel_frac": float(0.5 * (p8_l[0] + p8_r[0])),
        "fft_parseval_rearheel_min": float(min(p8_l[0], p8_r[0])),
        "fft_parseval_toe_frac": float(0.5 * (p8_l[7] + p8_r[7])),
        "fft_parseval_fore_to_heel": float(np.nanmean([ratio_fh_l, ratio_fh_r])),
        "fft_parseval_fore_to_heel_max": float(np.nanmax([ratio_fh_l, ratio_fh_r])),
        "fft_parseval_mid_to_heel": float(np.nanmean([ratio_mh_l, ratio_mh_r])),
        "fft_parseval_mid_to_heel_max": float(np.nanmax([ratio_mh_l, ratio_mh_r])),
        "fft_parseval_med_to_lat": float(np.nanmean([med_lat_l, med_lat_r])),
        "fft_heel_power_si_pct": symmetry_index(heel_frac_l, heel_frac_r),
        "fft_mid_power_si_pct": symmetry_index(mid_frac_l, mid_frac_r),
        "fft_fore_power_si_pct": symmetry_index(fore_frac_l, fore_frac_r),
        "fft_fore_heel_si_pct": symmetry_index(ratio_fh_l, ratio_fh_r),
        "fft_heel_hr_mean": float(np.nanmean([r_hl["hr"], r_hr["hr"]])),
        "fft_fore_hr_mean": float(np.nanmean([r_fl["hr"], r_fr["hr"]])),
        "fft_fore_hr_min": float(np.nanmin([r_fl["hr"], r_fr["hr"]])),
        "fft_coh_lr_f0": coh_lr_f0,
        "fft_coh_lr_2f0": coh_lr_2f0,
        "fft_coh_lr_loco": coh_lr_loco,
        "fft_coh_heel_lr_f0": coh_hlr_f0,
        "fft_coh_mid_lr_f0": coh_mlr_f0,
        "fft_coh_fore_lr_f0": coh_flr_f0,
        "fft_coh_8ch_lr_mean": float(np.nanmean(coh_8ch_lr)),
        "fft_coh_8ch_lr_min": float(np.nanmin(coh_8ch_lr)),
        "fft_coh_hf_f0": float(np.nanmean([coh_hfl, coh_hfr])),
        "fft_phase_lr_dev_rad": phase_lr_dev,
        "fft_phase_hf_f0_rad": float(np.nanmean([abs(ph_hfl), abs(ph_hfr)])),
        "fft_phase_ht_f0_rad": float(np.nanmean([abs(ph_htl), abs(ph_htr)])),
        "fft_phase_hm_f0_rad": float(np.nanmean([abs(ph_hml), abs(ph_hmr)])),
        "fft_phase_mf_f0_rad": float(np.nanmean([abs(ph_mfl), abs(ph_mfr)])),
        "fft_plv_12_uni": float(np.nanmean([stft_l["plv_12"], stft_r["plv_12"]])),
        "fft_plv_12_net": stft_net["plv_12"],
        "fft_plv_12_heel": float(np.nanmean([stft_hl["plv_12"], stft_hr["plv_12"]])),
        "stft_f0_cv_pct": float(np.nanmean([stft_l["f0_cv"], stft_r["f0_cv"]])),
        "stft_f0_iqr_Hz": float(np.nanmean([stft_l["f0_iqr"], stft_r["f0_iqr"]])),
        "stft_flux_mean": float(np.nanmean([stft_l["flux_mean"], stft_r["flux_mean"]])),
        "stft_flux_std": float(np.nanmean([stft_l["flux_std"], stft_r["flux_std"]])),
        "stft_net_flux_mean": stft_net["flux_mean"],
        "stft_mid_flux_mean": float(np.nanmean([stft_ml["flux_mean"], stft_mr["flux_mean"]])),
        "stft_heel_flux_mean": float(np.nanmean([stft_hl["flux_mean"], stft_hr["flux_mean"]])),
        "stft_harm_cv_pct": float(np.nanmean([stft_l["harm_cv"], stft_r["harm_cv"]])),
        "stft_centroid_std_Hz": float(np.nanmean([stft_l["cent_std"], stft_r["cent_std"]])),

        "shannon_spec_uni": sh_u_m,
        "shannon_spec_uni_max": sh_u_max,
        "shannon_spec_uni_si": sh_u_si,
        "shannon_spec_net": r_net["sh_all"],
        "shannon_spec_diff": r_diff["sh_all"],
        "shannon_spec_heel": sh_h_m,
        "shannon_spec_heel_min": sh_h_min,
        "shannon_spec_heel_si": sh_h_si,
        "shannon_spec_mid": sh_m_m,
        "shannon_spec_mid_min": sh_m_min,
        "shannon_spec_mid_si": sh_m_si,
        "shannon_spec_mid_to_heel": safe_ratio(sh_m_m, sh_h_m),
        "shannon_spec_mid_to_fore": safe_ratio(sh_m_m, sh_f_m),
        "shannon_spec_fore": sh_f_m,
        "shannon_spec_fore_min": sh_f_min,
        "shannon_spec_fore_si": sh_f_si,
        "shannon_spec_toe": sh_t_m,
        "shannon_spec_s4_latmid": float(np.nanmean([c8_l["sh_specs"][3], c8_r["sh_specs"][3]])),
        "shannon_spec_s5_medmid": float(np.nanmean([c8_l["sh_specs"][4], c8_r["sh_specs"][4]])),
        "shannon_spec_s4_min": float(np.nanmin([c8_l["sh_specs"][3], c8_r["sh_specs"][3]])),
        "shannon_spec_s5_min": float(np.nanmin([c8_l["sh_specs"][4], c8_r["sh_specs"][4]])),
        "shannon_spec_s6_min": float(np.nanmin([c8_l["sh_specs"][5], c8_r["sh_specs"][5]])),
        "shannon_spec_8ch_mean": sh16_mean,
        "shannon_spec_8ch_min": sh16_min,
        "shannon_spec_8ch_2ndmin": sh16_2ndmin,
        "shannon_spec_8ch_min_to_max": sh_min_to_max,
        "shannon_spec_8ch_2nd_to_max": sh_2nd_to_max,
        "shannon_spec_8ch_std": sh16_std,
        "shannon_spec_8ch_range": float(sh16_max - sh16_min) if not np.isnan(sh16_max) else np.nan,
        "shannon_harm_8ch_mean": shh16_mean,
        "shannon_harm_8ch_min": shh16_min,
        "shannon_harm_8ch_2ndmin": shh16_2ndmin,
        "shannon_mb_8ch_min": shmb16_min,
        "shannon_mb_8ch_2ndmin": shmb16_2ndmin,
        "shannon_mb_8ch_min_to_max": shmb_min_to_max,
        "shannon_spec_deriv": float(np.nanmean([r_dl["sh_all"], r_dr["sh_all"]])),
        "shannon_band_loco": float(np.nanmean([r_l["sh_loco"], r_r["sh_loco"]])),
        "shannon_band_mid": float(np.nanmean([r_l["sh_mid"], r_r["sh_mid"]])),
        "shannon_band_high": float(np.nanmean([r_l["sh_high"], r_r["sh_high"]])),
        "shannon_band_high_midfoot": float(np.nanmean([r_ml["sh_high"], r_mr["sh_high"]])),
        "shannon_multiband_uni": float(np.nanmean([r_l["sh_multiband"], r_r["sh_multiband"]])),
        "shannon_multiband_net": r_net["sh_multiband"],
        "shannon_multiband_heel": float(np.nanmean([r_hl["sh_multiband"], r_hr["sh_multiband"]])),
        "shannon_multiband_mid": float(np.nanmean([r_ml["sh_multiband"], r_mr["sh_multiband"]])),
        "shannon_stft_mean": float(np.nanmean([stft_l["sh_mean"], stft_r["sh_mean"]])),
        "shannon_stft_std": float(np.nanmean([stft_l["sh_std"], stft_r["sh_std"]])),
        "shannon_stft_p90": float(np.nanmean([stft_l["sh_p90"], stft_r["sh_p90"]])),
        "shannon_stft_cv_pct": float(np.nanmean([stft_l["sh_cv"], stft_r["sh_cv"]])),
        "shannon_stft_net_mean": stft_net["sh_mean"],
        "shannon_stft_net_std": stft_net["sh_std"],
        "shannon_stft_mid_mean": float(np.nanmean([stft_ml["sh_mean"], stft_mr["sh_mean"]])),
        "shannon_stft_mid_min": float(np.nanmin([stft_ml["sh_mean"], stft_mr["sh_mean"]])),
        "shannon_stft_fore_mean": float(np.nanmean([stft_fl["sh_mean"], stft_fr["sh_mean"]])),
        "shannon_jsd_flux_mean": float(np.nanmean([stft_l["jsd_flux_mean"], stft_r["jsd_flux_mean"]])),
        "shannon_jsd_flux_std": float(np.nanmean([stft_l["jsd_flux_std"], stft_r["jsd_flux_std"]])),
        "shannon_spatial_8ch": float(np.nanmean([sh_spatial_l, sh_spatial_r])),
        "shannon_spatial_8ch_min": float(min(sh_spatial_l, sh_spatial_r)),
        "shannon_spatial_si_pct": symmetry_index(sh_spatial_l, sh_spatial_r),
        "shannon_jsd_lr_psd": jsd_lr_psd,
        "shannon_jsd_lr_heel_psd": jsd_lr_heel_psd,
        "shannon_jsd_lr_mid_psd": jsd_lr_mid_psd,
        "shannon_jsd_lr_fore_psd": jsd_lr_fore_psd,
        "shannon_jsd_lr_8ch": jsd_lr_8ch,
        "shannon_jsd_lr_8ch_psd_mean": float(np.nanmean(jsd_lr_8ch_psds)),
        "shannon_jsd_lr_8ch_psd_max": float(np.nanmax(jsd_lr_8ch_psds)),
        "shannon_jsd_hf_psd": float(np.nanmean([jsd_hf_l, jsd_hf_r])),
        "shannon_jsd_hf_psd_max": float(np.nanmax([jsd_hf_l, jsd_hf_r])),
        "shannon_jsd_hm_psd": float(np.nanmean([jsd_hm_l, jsd_hm_r])),
        "shannon_jsd_mf_psd": float(np.nanmean([jsd_mf_l, jsd_mf_r])),
        "shannon_jsd_ht_psd": float(np.nanmean([jsd_ht_l, jsd_ht_r])),
        "shannon_jsd_s1s4_mean": jsd_s1s4_m,
        "shannon_jsd_s1s4_max": jsd_s1s4_max,
        "shannon_jsd_s1s5_mean": jsd_s1s5_m,
        "shannon_jsd_s1s5_max": jsd_s1s5_max,
        "shannon_jsd_s4s6_mean": jsd_s4s6_m,
        "shannon_jsd_s5s7_mean": jsd_s5s7_m,
        "shannon_jsd_s4s5_mean": jsd_s4s5_m,
    })
    return out


def compute_unbiased_autocorr(signal: np.ndarray, max_lag_samples: int) -> np.ndarray:
    sig = np.asarray(signal, dtype=float) - np.mean(signal)
    n = len(sig)
    if n < 50 or np.var(sig) < 1e-9:
        return np.full(max_lag_samples + 1, np.nan)
    n_fft = 2 ** int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(sig, n=n_fft)
    ac_raw = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    m_lag = min(n - 1, max_lag_samples)
    lags = np.arange(m_lag + 1)
    ac_unbiased = ac_raw[:m_lag + 1] / (n - lags)
    ac_norm = ac_unbiased / (ac_unbiased[0] + 1e-12)
    if len(ac_norm) < max_lag_samples + 1:
        ac_norm = np.concatenate([ac_norm, np.full(max_lag_samples + 1 - len(ac_norm), np.nan)])
    return ac_norm


def decorrelation_time_norm(ac: np.ndarray, t_stride: float, fs: float = 100.0, level: float = 0.5) -> float:
    if np.all(np.isnan(ac)):
        return np.nan
    max_search = min(len(ac) - 1, int(0.65 * t_stride * fs))
    for i in range(1, max_search):
        if ac[i] <= level:
            frac = (ac[i - 1] - level) / (ac[i - 1] - ac[i] + 1e-12)
            return float(((i - 1 + frac) / fs) / (t_stride + 1e-9))
    return float(max_search / fs / (t_stride + 1e-9))


def compute_normalized_xcorr(sig_a: np.ndarray, sig_b: np.ndarray, max_lag_samples: int):
    a = np.asarray(sig_a, dtype=float) - np.mean(sig_a)
    b = np.asarray(sig_b, dtype=float) - np.mean(sig_b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    denom = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
    lags = np.arange(-max_lag_samples, max_lag_samples + 1)
    if n < 50 or denom < 1e-9:
        return lags, np.full(len(lags), np.nan)
    n_fft = 2 ** int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(b, n=n_fft) * np.conj(np.fft.rfft(a, n=n_fft)), n=n_fft) / denom
    return lags, np.concatenate([cc[n_fft - max_lag_samples:n_fft], cc[:max_lag_samples + 1]])


def hilbert_band_envelope(sig: np.ndarray, fs: float = 100.0, low_hz: float = 3.0, high_hz: float = 15.0) -> np.ndarray:
    x = np.asarray(sig, dtype=float) - np.mean(sig)
    if len(x) < 100 or np.std(x) < 1e-9:
        return np.zeros_like(x)
    b, a = butter(3, [low_hz / (0.5 * fs), high_hz / (0.5 * fs)], btype="band")
    return np.abs(hilbert(filtfilt(b, a, x)))


def extract_autocorr_and_xcorr(
    sigs: Dict[str, np.ndarray],
    sensors_l: np.ndarray,
    sensors_r: np.ndarray,
    f0_hz: float,
    fs: float = 100.0,
) -> Dict[str, float]:
    t_stride = (1.0 / f0_hz) if (not np.isnan(f0_hz) and 0.45 <= f0_hz <= 1.65) else 1.10
    max_lag = int(max(6.5, 5.5 * t_stride) * fs)

    def pk_win(ac: np.ndarray, t0: float, t1: float, find_min: bool = False):
        i0 = max(1, int(round(t0 * fs)))
        i1 = min(len(ac) - 1, int(round(t1 * fs)))
        if i1 <= i0 or np.all(np.isnan(ac[i0:i1 + 1])):
            return np.nan, -1
        seg = ac[i0:i1 + 1]
        ir = int(np.nanargmin(seg)) if find_min else int(np.nanargmax(seg))
        return float(seg[ir]), i0 + ir

    ac_net = compute_unbiased_autocorr(sigs["Net"], max_lag)
    ac_l, ac_r = compute_unbiased_autocorr(sigs["L"], max_lag), compute_unbiased_autocorr(sigs["R"], max_lag)
    ac_diff = compute_unbiased_autocorr(sigs["Diff"], max_lag)
    ac_hl, ac_hr = compute_unbiased_autocorr(sigs["Heel_L"], max_lag), compute_unbiased_autocorr(sigs["Heel_R"], max_lag)
    ac_ml, ac_mr = compute_unbiased_autocorr(sigs["Mid_L"], max_lag), compute_unbiased_autocorr(sigs["Mid_R"], max_lag)
    ac_fl, ac_fr = compute_unbiased_autocorr(sigs["Fore_L"], max_lag), compute_unbiased_autocorr(sigs["Fore_R"], max_lag)
    ac_tl, ac_tr = compute_unbiased_autocorr(sigs["Toe_L"], max_lag), compute_unbiased_autocorr(sigs["Toe_R"], max_lag)
    ac_dl, ac_dr = compute_unbiased_autocorr(sigs["dL"], int(2.5 * fs)), compute_unbiased_autocorr(sigs["dR"], int(2.5 * fs))
    ac_dnet = compute_unbiased_autocorr(sigs["dNet"], int(2.5 * fs))
    ac_d2net = compute_unbiased_autocorr(np.diff(sigs["dNet"]), int(2.5 * fs))

    dec_l, dec_r = decorrelation_time_norm(ac_l, t_stride, fs, 0.5), decorrelation_time_norm(ac_r, t_stride, fs, 0.5)
    dec_hl, dec_hr = decorrelation_time_norm(ac_hl, t_stride, fs, 0.5), decorrelation_time_norm(ac_hr, t_stride, fs, 0.5)
    dec_ml, dec_mr = decorrelation_time_norm(ac_ml, t_stride, fs, 0.5), decorrelation_time_norm(ac_mr, t_stride, fs, 0.5)
    dec_fl, dec_fr = decorrelation_time_norm(ac_fl, t_stride, fs, 0.5), decorrelation_time_norm(ac_fr, t_stride, fs, 0.5)
    dec0_ml, dec0_mr = decorrelation_time_norm(ac_ml, t_stride, fs, 0.0), decorrelation_time_norm(ac_mr, t_stride, fs, 0.0)
    dec25_ml, dec25_mr = decorrelation_time_norm(ac_ml, t_stride, fs, 0.25), decorrelation_time_norm(ac_mr, t_stride, fs, 0.25)

    ac_8ch_stride, ac_8ch_trough = [], []
    dec50_8ch, dec25_8ch, dec0_8ch, dec_s4, dec_s5 = [], [], [], [], []
    for k in range(8):
        acl_k = compute_unbiased_autocorr(sensors_l[:, k], int(2.2 * fs))
        acr_k = compute_unbiased_autocorr(sensors_r[:, k], int(2.2 * fs))
        ac_8ch_stride.extend([
            pk_win(acl_k, 0.80 * t_stride, 1.22 * t_stride)[0],
            pk_win(acr_k, 0.80 * t_stride, 1.22 * t_stride)[0],
        ])
        ac_8ch_trough.extend([
            pk_win(acl_k, 0.35 * t_stride, 0.65 * t_stride, find_min=True)[0],
            pk_win(acr_k, 0.35 * t_stride, 0.65 * t_stride, find_min=True)[0],
        ])
        d50_l, d50_r = decorrelation_time_norm(acl_k, t_stride, fs, 0.5), decorrelation_time_norm(acr_k, t_stride, fs, 0.5)
        dec50_8ch.extend([d50_l, d50_r])
        dec25_8ch.extend([decorrelation_time_norm(acl_k, t_stride, fs, 0.25), decorrelation_time_norm(acr_k, t_stride, fs, 0.25)])
        dec0_8ch.extend([decorrelation_time_norm(acl_k, t_stride, fs, 0.0), decorrelation_time_norm(acr_k, t_stride, fs, 0.0)])
        if k == 3:
            dec_s4 = [d50_l, d50_r]
        elif k == 4:
            dec_s5 = [d50_l, d50_r]

    def sorted_ext(arr):
        v = np.sort([x for x in arr if not np.isnan(x)])
        if len(v) < 3:
            return np.nan, np.nan, np.nan, np.nan
        return float(np.mean(v)), float(v[0]), float(v[-2]), float(v[-1])

    d50_mean, d50_min, d50_2ndmax, d50_max = sorted_ext(dec50_8ch)
    d25_mean, _, d25_2ndmax, d25_max = sorted_ext(dec25_8ch)
    d0_mean, _, d0_2ndmax, d0_max = sorted_ext(dec0_8ch)

    ac_env_hl = compute_unbiased_autocorr(hilbert_band_envelope(sigs["Heel_L"], fs), int(2.5 * fs))
    ac_env_hr = compute_unbiased_autocorr(hilbert_band_envelope(sigs["Heel_R"], fs), int(2.5 * fs))
    ac_env_fl = compute_unbiased_autocorr(hilbert_band_envelope(sigs["Fore_L"], fs), int(2.5 * fs))
    ac_env_fr = compute_unbiased_autocorr(hilbert_band_envelope(sigs["Fore_R"], fs), int(2.5 * fs))
    ac_env_net = compute_unbiased_autocorr(hilbert_band_envelope(sigs["Net"], fs), int(2.5 * fs))

    step_net, _ = pk_win(ac_net, 0.35 * t_stride, 0.65 * t_stride)
    stride_net, idx_tau2 = pk_win(ac_net, 0.80 * t_stride, 1.22 * t_stride)
    sym_net = float(step_net / stride_net) if (not np.isnan(step_net) and not np.isnan(stride_net) and abs(stride_net) > 1e-6) else np.nan
    trough_net, _ = pk_win(ac_net, 0.12 * t_stride, 0.42 * t_stride, find_min=True)

    w_sh = int(0.10 * fs)
    sharp_net = (
        float(stride_net - 0.5 * (ac_net[idx_tau2 - w_sh] + ac_net[idx_tau2 + w_sh]))
        if (idx_tau2 > w_sh and idx_tau2 + w_sh < len(ac_net) and not np.isnan(stride_net))
        else np.nan
    )

    trough_l, _ = pk_win(ac_l, 0.35 * t_stride, 0.65 * t_stride, find_min=True)
    trough_r, _ = pk_win(ac_r, 0.35 * t_stride, 0.65 * t_stride, find_min=True)

    def multicycle_peaks(ac: np.ndarray) -> List[float]:
        return [pk_win(ac, (k - 0.22) * t_stride, (k + 0.22) * t_stride)[0] for k in range(1, 6)]

    pks_l, pks_r = multicycle_peaks(ac_l), multicycle_peaks(ac_r)

    def decay_ratio(pks: List[float], k_idx: int) -> float:
        return float(pks[k_idx] / pks[0]) if (not np.isnan(pks[0]) and not np.isnan(pks[k_idx]) and pks[0] > 0.05) else np.nan

    def exp_decay_rate(pks: List[float]) -> float:
        ks, ys = [], []
        for k, v in enumerate(pks, start=1):
            if not np.isnan(v) and v > 0.02:
                ks.append(k)
                ys.append(math.log(v))
        return float(-np.polyfit(ks, ys, 1)[0]) if len(ks) >= 3 else np.nan

    diff_neg, _ = pk_win(ac_diff, 0.35 * t_stride, 0.65 * t_stride, find_min=True)
    diff_stride, _ = pk_win(ac_diff, 0.80 * t_stride, 1.22 * t_stride)

    heel_l1, _ = pk_win(ac_hl, 0.80 * t_stride, 1.22 * t_stride)
    heel_r1, _ = pk_win(ac_hr, 0.80 * t_stride, 1.22 * t_stride)
    mid_l1, _ = pk_win(ac_ml, 0.80 * t_stride, 1.22 * t_stride)
    mid_r1, _ = pk_win(ac_mr, 0.80 * t_stride, 1.22 * t_stride)
    fore_l1, _ = pk_win(ac_fl, 0.80 * t_stride, 1.22 * t_stride)
    fore_r1, _ = pk_win(ac_fr, 0.80 * t_stride, 1.22 * t_stride)
    toe_l1, _ = pk_win(ac_tl, 0.80 * t_stride, 1.22 * t_stride)
    toe_r1, _ = pk_win(ac_tr, 0.80 * t_stride, 1.22 * t_stride)

    deriv_l1, _ = pk_win(ac_dl, 0.80 * t_stride, 1.22 * t_stride)
    deriv_r1, _ = pk_win(ac_dr, 0.80 * t_stride, 1.22 * t_stride)
    deriv_net_step, _ = pk_win(ac_dnet, 0.35 * t_stride, 0.65 * t_stride)
    deriv_net_stride, _ = pk_win(ac_dnet, 0.80 * t_stride, 1.22 * t_stride)
    deriv2_net_step, _ = pk_win(ac_d2net, 0.35 * t_stride, 0.65 * t_stride)

    env_hl1, _ = pk_win(ac_env_hl, 0.80 * t_stride, 1.22 * t_stride)
    env_hr1, _ = pk_win(ac_env_hr, 0.80 * t_stride, 1.22 * t_stride)
    env_fl1, _ = pk_win(ac_env_fl, 0.80 * t_stride, 1.22 * t_stride)
    env_fr1, _ = pk_win(ac_env_fr, 0.80 * t_stride, 1.22 * t_stride)
    env_net_step, _ = pk_win(ac_env_net, 0.35 * t_stride, 0.65 * t_stride)

    win_len, hop_len = int(10.0 * fs), int(2.5 * fs)
    n_sig = len(sigs["Net"])
    loc_stride_vals, loc_step_vals, loc_tau2_vals = [], [], []
    if n_sig >= win_len + hop_len:
        ml_loc = int(1.6 * t_stride * fs)
        for st in range(0, n_sig - win_len + 1, hop_len):
            ac_w = compute_unbiased_autocorr(sigs["Net"][st:st + win_len], ml_loc)
            v_st, _ = pk_win(ac_w, 0.35 * t_stride, 0.65 * t_stride)
            v_str, i_str = pk_win(ac_w, 0.78 * t_stride, 1.25 * t_stride)
            if not np.isnan(v_str) and i_str > 0:
                loc_stride_vals.append(v_str)
                loc_tau2_vals.append(i_str / fs)
            if not np.isnan(v_st):
                loc_step_vals.append(v_st)

    def corr_matrix_metrics(sens_mat: np.ndarray):
        C = np.nan_to_num(np.corrcoef(sens_mat, rowvar=False), nan=0.0)
        np.fill_diagonal(C, 1.0)
        eigs = np.maximum(np.linalg.eigvalsh(C), 1e-12)
        return C, shannon_entropy_prob(eigs, True), float(np.max(eigs) / np.sum(eigs)), float(np.mean(C[~np.eye(8, dtype=bool)]))

    C_l, h_eig_l, dom_l, off_l = corr_matrix_metrics(sensors_l)
    C_r, h_eig_r, dom_r, off_r = corr_matrix_metrics(sensors_r)
    mat_asym_frob = float(np.linalg.norm(C_l - C_r, ord="fro") / 8.0)

    xc_ml = int(1.0 * fs)
    lg_lr, xc_lr = compute_normalized_xcorr(sigs["L"], sigs["R"], xc_ml)
    xc_lr_zero = float(xc_lr[xc_ml])
    m_pos = (lg_lr >= int(0.30 * t_stride * fs)) & (lg_lr <= int(0.70 * t_stride * fs))
    m_neg = (lg_lr <= -int(0.30 * t_stride * fs)) & (lg_lr >= -int(0.70 * t_stride * fs))
    xc_lr_pk = float(np.nanmax(xc_lr[m_pos | m_neg])) if np.any(m_pos | m_neg) else np.nan
    if np.any(m_pos) and np.any(m_neg) and not np.all(np.isnan(xc_lr)):
        lp = float(lg_lr[m_pos][int(np.argmax(xc_lr[m_pos]))] / fs)
        ln = float(abs(lg_lr[m_neg][int(np.argmax(xc_lr[m_neg]))]) / fs)
        xc_lr_phase_asym = symmetry_index(lp, ln)
    else:
        xc_lr_phase_asym = np.nan

    def xcorr_half_peak(a: np.ndarray, b: np.ndarray) -> float:
        lg, xc = compute_normalized_xcorr(a, b, xc_ml)
        mm = ((lg >= int(0.30 * t_stride * fs)) & (lg <= int(0.70 * t_stride * fs))) | (
            (lg <= -int(0.30 * t_stride * fs)) & (lg >= -int(0.70 * t_stride * fs))
        )
        return float(np.nanmax(xc[mm])) if np.any(mm) and not np.all(np.isnan(xc[mm])) else np.nan

    xc_hom_pks = [xcorr_half_peak(sensors_l[:, k], sensors_r[:, k]) for k in range(8)]

    def zone_xcorr(a: np.ndarray, b: np.ndarray):
        ml = int(0.60 * fs)
        lg, xc = compute_normalized_xcorr(a, b, ml)
        if np.all(np.isnan(xc)):
            return np.nan, np.nan, np.nan
        z0 = float(xc[ml])
        pm = (lg >= 0) & (lg <= int(0.55 * fs))
        bi = int(np.argmax(xc[pm]))
        return float((lg[pm][bi] / fs) / (t_stride + 1e-9)), z0, float(xc[pm][bi])

    hf_lag_l, hf_z0_l, hf_pk_l = zone_xcorr(sigs["Heel_L"], sigs["Fore_L"])
    hf_lag_r, hf_z0_r, hf_pk_r = zone_xcorr(sigs["Heel_R"], sigs["Fore_R"])
    ht_lag_l, ht_z0_l, ht_pk_l = zone_xcorr(sigs["RearHeel_L"], sigs["Toe_L"])
    ht_lag_r, ht_z0_r, ht_pk_r = zone_xcorr(sigs["RearHeel_R"], sigs["Toe_R"])
    hm_lag_l, hm_z0_l, hm_pk_l = zone_xcorr(sigs["Heel_L"], sigs["Mid_L"])
    hm_lag_r, hm_z0_r, hm_pk_r = zone_xcorr(sigs["Heel_R"], sigs["Mid_R"])
    mf_lag_l, mf_z0_l, mf_pk_l = zone_xcorr(sigs["Mid_L"], sigs["Fore_L"])
    mf_lag_r, mf_z0_r, mf_pk_r = zone_xcorr(sigs["Mid_R"], sigs["Fore_R"])
    s14_lag_l, s14_z0_l, s14_pk_l = zone_xcorr(sensors_l[:, 0], sensors_l[:, 3])
    s14_lag_r, s14_z0_r, s14_pk_r = zone_xcorr(sensors_r[:, 0], sensors_r[:, 3])
    s46_lag_l, s46_z0_l, s46_pk_l = zone_xcorr(sensors_l[:, 3], sensors_l[:, 5])
    s46_lag_r, s46_z0_r, s46_pk_r = zone_xcorr(sensors_r[:, 3], sensors_r[:, 5])
    s57_lag_l, s57_z0_l, s57_pk_l = zone_xcorr(sensors_l[:, 4], sensors_l[:, 6])
    s57_lag_r, s57_z0_r, s57_pk_r = zone_xcorr(sensors_r[:, 4], sensors_r[:, 6])

    ml_z0_l = float(np.corrcoef(sigs["Med_L"], sigs["Lat_L"])[0, 1]) if np.std(sigs["Med_L"]) > 1e-6 and np.std(sigs["Lat_L"]) > 1e-6 else np.nan
    ml_z0_r = float(np.corrcoef(sigs["Med_R"], sigs["Lat_R"])[0, 1]) if np.std(sigs["Med_R"]) > 1e-6 and np.std(sigs["Lat_R"]) > 1e-6 else np.nan

    return {
        "ac_step_reg_net": step_net,
        "ac_stride_reg_net": stride_net,
        "ac_sym_ratio_net": sym_net,
        "ac_trough_net": trough_net,
        "ac_peak_sharpness_net": sharp_net,
        "ac_decorr_uni": float(np.nanmean([dec_l, dec_r])),
        "ac_decorr_uni_max": float(np.nanmax([dec_l, dec_r])),
        "ac_decorr_net": decorrelation_time_norm(ac_net, t_stride, fs, 0.5),
        "ac_decorr_heel": float(np.nanmean([dec_hl, dec_hr])),
        "ac_decorr_mid": float(np.nanmean([dec_ml, dec_mr])),
        "ac_decorr_mid_max": float(np.nanmax([dec_ml, dec_mr])),
        "ac_decorr_mid_to_heel": safe_ratio(float(np.nanmean([dec_ml, dec_mr])), float(np.nanmean([dec_hl, dec_hr]))),
        "ac_decorr25_mid_max": float(np.nanmax([dec25_ml, dec25_mr])),
        "ac_decorr0_mid_max": float(np.nanmax([dec0_ml, dec0_mr])),
        "ac_decorr_fore": float(np.nanmean([dec_fl, dec_fr])),
        "ac_decorr_fore_max": float(np.nanmax([dec_fl, dec_fr])),
        "ac_decorr_s4_max": float(np.nanmax(dec_s4)),
        "ac_decorr_s5_max": float(np.nanmax(dec_s5)),
        "ac_decorr_8ch_mean": d50_mean,
        "ac_decorr_8ch_max": d50_max,
        "ac_decorr_8ch_2ndmax": d50_2ndmax,
        "ac_decorr_8ch_max_to_min": safe_ratio(d50_2ndmax, d50_min),
        "ac_decorr25_8ch_2ndmax": d25_2ndmax,
        "ac_decorr0_8ch_2ndmax": d0_2ndmax,
        "ac_uni_stride_reg": float(np.nanmean([pks_l[0], pks_r[0]])),
        "ac_uni_stride_min": float(np.nanmin([pks_l[0], pks_r[0]])),
        "ac_uni_si_pct": symmetry_index(pks_l[0], pks_r[0]),
        "ac_uni_trough_tau1": float(np.nanmean([trough_l, trough_r])),
        "ac_8ch_trough_max": float(np.nanmax(ac_8ch_trough)),
        "ac_decay_2to1": float(np.nanmean([decay_ratio(pks_l, 1), decay_ratio(pks_r, 1)])),
        "ac_decay_3to1": float(np.nanmean([decay_ratio(pks_l, 2), decay_ratio(pks_r, 2)])),
        "ac_decay_5to1": float(np.nanmean([decay_ratio(pks_l, 4), decay_ratio(pks_r, 4)])),
        "ac_decay_exp_rate": float(np.nanmean([exp_decay_rate(pks_l), exp_decay_rate(pks_r)])),
        "ac_diff_step_neg": float(-diff_neg) if not np.isnan(diff_neg) else np.nan,
        "ac_diff_stride_reg": diff_stride,
        "ac_heel_stride_reg": float(np.nanmean([heel_l1, heel_r1])),
        "ac_heel_stride_min": float(np.nanmin([heel_l1, heel_r1])),
        "ac_mid_stride_reg": float(np.nanmean([mid_l1, mid_r1])),
        "ac_mid_stride_min": float(np.nanmin([mid_l1, mid_r1])),
        "ac_fore_stride_reg": float(np.nanmean([fore_l1, fore_r1])),
        "ac_fore_stride_min": float(np.nanmin([fore_l1, fore_r1])),
        "ac_toe_stride_reg": float(np.nanmean([toe_l1, toe_r1])),
        "ac_8ch_stride_mean": float(np.nanmean(ac_8ch_stride)),
        "ac_8ch_stride_min": float(np.nanmin(ac_8ch_stride)),
        "ac_heel_si_pct": symmetry_index(heel_l1, heel_r1),
        "ac_fore_si_pct": symmetry_index(fore_l1, fore_r1),
        "ac_deriv_stride_reg_uni": float(np.nanmean([deriv_l1, deriv_r1])),
        "ac_deriv_step_reg_net": deriv_net_step,
        "ac_deriv_stride_reg_net": deriv_net_stride,
        "ac_deriv2_step_reg_net": deriv2_net_step,
        "ac_env_heel_stride_reg": float(np.nanmean([env_hl1, env_hr1])),
        "ac_env_fore_stride_reg": float(np.nanmean([env_fl1, env_fr1])),
        "ac_env_net_step_reg": env_net_step,
        "ac_local_stride_mean": float(np.mean(loc_stride_vals)) if len(loc_stride_vals) >= 3 else np.nan,
        "ac_local_stride_std": float(np.std(loc_stride_vals, ddof=1)) if len(loc_stride_vals) >= 3 else np.nan,
        "ac_local_stride_min": float(np.min(loc_stride_vals)) if len(loc_stride_vals) >= 3 else np.nan,
        "ac_local_tau2_cv_pct": float(100.0 * np.std(loc_tau2_vals, ddof=1) / (np.mean(loc_tau2_vals) + 1e-9)) if len(loc_tau2_vals) >= 3 else np.nan,
        "ac_local_step_std": float(np.std(loc_step_vals, ddof=1)) if len(loc_step_vals) >= 3 else np.nan,
        "shannon_eig_corr_mean": float(np.nanmean([h_eig_l, h_eig_r])),
        "shannon_eig_corr_min": float(np.nanmin([h_eig_l, h_eig_r])),
        "shannon_eig_corr_si": symmetry_index(h_eig_l, h_eig_r),
        "xc_corr_dom_eig_mean": float(np.nanmean([dom_l, dom_r])),
        "xc_corr_dom_eig_max": float(np.nanmax([dom_l, dom_r])),
        "xc_8ch_offdiag_mean": float(np.nanmean([off_l, off_r])),
        "xc_8ch_offdiag_max": float(np.nanmax([off_l, off_r])),
        "xc_8ch_mat_asym_frob": mat_asym_frob,
        "xc_mat_hm_mean": float(np.nanmean([float(np.mean(C_l[0:3, 3:5])), float(np.mean(C_r[0:3, 3:5]))])),
        "xc_mat_mf_mean": float(np.nanmean([float(np.mean(C_l[3:5, 5:8])), float(np.mean(C_r[3:5, 5:8]))])),
        "xc_mat_hf_mean": float(np.nanmean([float(np.mean(C_l[0:3, 5:8])), float(np.mean(C_r[0:3, 5:8]))])),
        "xc_mat_hf_max": float(np.nanmax([float(np.mean(C_l[0:3, 5:8])), float(np.mean(C_r[0:3, 5:8]))])),
        "xc_lr_zero_lag": xc_lr_zero,
        "xc_lr_max_peak": xc_lr_pk,
        "xc_lr_phase_asym_pct": xc_lr_phase_asym,
        "xc_heel_lr_peak": xcorr_half_peak(sigs["Heel_L"], sigs["Heel_R"]),
        "xc_mid_lr_peak": xcorr_half_peak(sigs["Mid_L"], sigs["Mid_R"]),
        "xc_fore_lr_peak": xcorr_half_peak(sigs["Fore_L"], sigs["Fore_R"]),
        "xc_homologous_8ch_mean": float(np.nanmean(xc_hom_pks)),
        "xc_homologous_8ch_min": float(np.nanmin(xc_hom_pks)),
        "xc_hf_lag_norm": float(np.nanmean([hf_lag_l, hf_lag_r])),
        "xc_hf_zero_lag": float(np.nanmean([hf_z0_l, hf_z0_r])),
        "xc_hf_max_peak": float(np.nanmean([hf_pk_l, hf_pk_r])),
        "xc_hf_max_peak_min": float(np.nanmin([hf_pk_l, hf_pk_r])),
        "xc_ht_lag_norm": float(np.nanmean([ht_lag_l, ht_lag_r])),
        "xc_ht_zero_lag": float(np.nanmean([ht_z0_l, ht_z0_r])),
        "xc_ht_zero_lag_max": float(np.nanmax([ht_z0_l, ht_z0_r])),
        "xc_ht_max_peak": float(np.nanmean([ht_pk_l, ht_pk_r])),
        "xc_ht_max_peak_min": float(np.nanmin([ht_pk_l, ht_pk_r])),
        "xc_hm_lag_norm": float(np.nanmean([hm_lag_l, hm_lag_r])),
        "xc_hm_zero_lag": float(np.nanmean([hm_z0_l, hm_z0_r])),
        "xc_hm_max_peak": float(np.nanmean([hm_pk_l, hm_pk_r])),
        "xc_mf_lag_norm": float(np.nanmean([mf_lag_l, mf_lag_r])),
        "xc_mf_zero_lag": float(np.nanmean([mf_z0_l, mf_z0_r])),
        "xc_mf_max_peak": float(np.nanmean([mf_pk_l, mf_pk_r])),
        "xc_s14_max_peak_min": float(np.nanmin([s14_pk_l, s14_pk_r])),
        "xc_s46_max_peak_min": float(np.nanmin([s46_pk_l, s46_pk_r])),
        "xc_s57_max_peak_min": float(np.nanmin([s57_pk_l, s57_pk_r])),
        "xc_s14_zero_lag_max": float(np.nanmax([s14_z0_l, s14_z0_r])),
        "xc_med_lat_zero_lag": float(np.nanmean([ml_z0_l, ml_z0_r])),
    }


def sample_and_fuzzy_entropy(signal: np.ndarray, m: int = 2, r_factor: float = 0.2, fuzzy_n: int = 2):
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n < 60:
        return np.nan, np.nan
    sd = float(np.std(x, ddof=1))
    if sd < 1e-9:
        return np.nan, np.nan
    r = r_factor * sd
    n_t = n - m
    u_m = np.lib.stride_tricks.sliding_window_view(x, m)[:n_t]
    u_m1 = np.lib.stride_tricks.sliding_window_view(x, m + 1)[:n_t]
    b_cnt = int(np.sum(pdist(u_m, metric="chebyshev") <= r))
    a_cnt = int(np.sum(pdist(u_m1, metric="chebyshev") <= r))
    samp_en = float(-math.log(a_cnt / b_cnt)) if (b_cnt > 0 and a_cnt > 0) else np.nan

    u_m_c = u_m - np.mean(u_m, axis=1, keepdims=True)
    u_m1_c = u_m1 - np.mean(u_m1, axis=1, keepdims=True)
    phi_m = float(np.mean(np.exp(-((pdist(u_m_c, metric="chebyshev") / r) ** fuzzy_n))))
    phi_m1 = float(np.mean(np.exp(-((pdist(u_m1_c, metric="chebyshev") / r) ** fuzzy_n))))
    fuzzy_en = float(math.log(phi_m / phi_m1)) if (phi_m > 1e-12 and phi_m1 > 1e-12) else np.nan
    return samp_en, fuzzy_en


def sample_entropy_only(signal: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n < 50:
        return np.nan
    sd = float(np.std(x, ddof=1))
    if sd < 1e-9:
        return np.nan
    r = r_factor * sd
    n_t = n - m
    u_m = np.lib.stride_tricks.sliding_window_view(x, m)[:n_t]
    u_m1 = np.lib.stride_tricks.sliding_window_view(x, m + 1)[:n_t]
    b_cnt = int(np.sum(pdist(u_m, metric="chebyshev") <= r))
    if b_cnt == 0:
        return np.nan
    a_cnt = int(np.sum(pdist(u_m1, metric="chebyshev") <= r))
    return float(-math.log(a_cnt / b_cnt)) if a_cnt > 0 else np.nan


def coarse_grain(signal: np.ndarray, scale: int) -> np.ndarray:
    n_trim = (len(signal) // scale) * scale
    return signal[:n_trim].reshape(-1, scale).mean(axis=1) if n_trim >= scale * 40 else np.array([])


def permutation_entropy(signal: np.ndarray, order: int = 4, delay: int = 2) -> float:
    x = np.asarray(signal, dtype=float)
    n = len(x)
    span = (order - 1) * delay
    if n <= span + 20:
        return np.nan
    idx = np.arange(n - span)[:, None] + np.arange(order)[None, :] * delay
    wins = x[idx]
    rng = np.random.default_rng(42)
    wins_j = wins + rng.normal(0.0, 1e-7 * (float(np.std(x)) + 1.0), size=wins.shape)
    pats = np.argsort(wins_j, axis=1)
    codes = pats @ (order ** np.arange(order))
    _, counts = np.unique(codes, return_counts=True)
    probs = counts / np.sum(counts)
    return float(-np.sum(probs * np.log(probs)) / math.log(float(math.factorial(order))))


def amplitude_shannon_entropy(signal: np.ndarray, n_bins: int = 20) -> float:
    x = np.asarray(signal, dtype=float)
    sd = float(np.std(x))
    if len(x) < 50 or sd < 1e-9:
        return np.nan
    z = (x - np.mean(x)) / sd
    hist, _ = np.histogram(z, bins=n_bins, range=(-3.0, 3.0))
    return shannon_entropy_prob(hist, normalize=True)


def extract_time_entropy_features(
    sigs: Dict[str, np.ndarray],
    sensors_l: np.ndarray,
    sensors_r: np.ndarray,
    fs: float = 100.0,
) -> Dict[str, float]:
    decim = max(1, int(round(fs / 20.0)))
    fixed_len_raw = int(34.0 * fs)

    def prep_fixed(sig: np.ndarray) -> np.ndarray:
        if len(sig) > fixed_len_raw:
            start = (len(sig) - fixed_len_raw) // 2
            sig = sig[start:start + fixed_len_raw]
        return sig[::decim]

    s_l, s_r = prep_fixed(sigs["L"]), prep_fixed(sigs["R"])
    s_net, s_diff = prep_fixed(sigs["Net"]), prep_fixed(sigs["Diff"])
    s_hl, s_hr = prep_fixed(sigs["Heel_L"]), prep_fixed(sigs["Heel_R"])
    s_ml, s_mr = prep_fixed(sigs["Mid_L"]), prep_fixed(sigs["Mid_R"])
    s_fl, s_fr = prep_fixed(sigs["Fore_L"]), prep_fixed(sigs["Fore_R"])

    se_l, fe_l = sample_and_fuzzy_entropy(s_l)
    se_r, fe_r = sample_and_fuzzy_entropy(s_r)
    se_net, fe_net = sample_and_fuzzy_entropy(s_net)
    se_diff, fe_diff = sample_and_fuzzy_entropy(s_diff)
    se_hl, fe_hl = sample_and_fuzzy_entropy(s_hl)
    se_hr, fe_hr = sample_and_fuzzy_entropy(s_hr)
    se_ml, fe_ml = sample_and_fuzzy_entropy(s_ml)
    se_mr, fe_mr = sample_and_fuzzy_entropy(s_mr)
    se_fl, fe_fl = sample_and_fuzzy_entropy(s_fl)
    se_fr, fe_fr = sample_and_fuzzy_entropy(s_fr)

    mse2_l, mse2_r = sample_entropy_only(coarse_grain(s_l, 2)), sample_entropy_only(coarse_grain(s_r, 2))
    mse3_l, mse3_r = sample_entropy_only(coarse_grain(s_l, 3)), sample_entropy_only(coarse_grain(s_r, 3))
    mse4_l, mse4_r = sample_entropy_only(coarse_grain(s_l, 4)), sample_entropy_only(coarse_grain(s_r, 4))
    mse2_net = sample_entropy_only(coarse_grain(s_net, 2))
    mse3_net = sample_entropy_only(coarse_grain(s_net, 3))
    mse4_net = sample_entropy_only(coarse_grain(s_net, 4))

    mse1_uni = float(np.nanmean([se_l, se_r]))
    mse2_uni = float(np.nanmean([mse2_l, mse2_r]))
    mse3_uni = float(np.nanmean([mse3_l, mse3_r]))
    mse4_uni = float(np.nanmean([mse4_l, mse4_r]))

    pe_8ch = [permutation_entropy(prep_fixed(sensors_l[:, k]), 4, 2) for k in range(8)] + [
        permutation_entropy(prep_fixed(sensors_r[:, k]), 4, 2) for k in range(8)
    ]

    mi_lr, cond_lr = shannon_mi_and_cond(sigs["L"], sigs["R"])
    mi_hlr, _ = shannon_mi_and_cond(sigs["Heel_L"], sigs["Heel_R"])
    mi_mlr, _ = shannon_mi_and_cond(sigs["Mid_L"], sigs["Mid_R"])
    mi_flr, _ = shannon_mi_and_cond(sigs["Fore_L"], sigs["Fore_R"])
    mi_hf_l, cond_hf_l = shannon_mi_and_cond(sigs["Heel_L"], sigs["Fore_L"])
    mi_hf_r, cond_hf_r = shannon_mi_and_cond(sigs["Heel_R"], sigs["Fore_R"])
    mi_hm_l, cond_hm_l = shannon_mi_and_cond(sigs["Heel_L"], sigs["Mid_L"])
    mi_hm_r, cond_hm_r = shannon_mi_and_cond(sigs["Heel_R"], sigs["Mid_R"])
    mi_mf_l, cond_mf_l = shannon_mi_and_cond(sigs["Mid_L"], sigs["Fore_L"])
    mi_mf_r, cond_mf_r = shannon_mi_and_cond(sigs["Mid_R"], sigs["Fore_R"])
    mi_medlat_l, _ = shannon_mi_and_cond(sigs["Med_L"], sigs["Lat_L"])
    mi_medlat_r, _ = shannon_mi_and_cond(sigs["Med_R"], sigs["Lat_R"])

    sha_l, sha_r = amplitude_shannon_entropy(sigs["L"]), amplitude_shannon_entropy(sigs["R"])
    sha_hl, sha_hr = amplitude_shannon_entropy(sigs["Heel_L"]), amplitude_shannon_entropy(sigs["Heel_R"])
    sha_ml, sha_mr = amplitude_shannon_entropy(sigs["Mid_L"]), amplitude_shannon_entropy(sigs["Mid_R"])
    sha_fl, sha_fr = amplitude_shannon_entropy(sigs["Fore_L"]), amplitude_shannon_entropy(sigs["Fore_R"])
    sha_tl, sha_tr = amplitude_shannon_entropy(sigs["Toe_L"]), amplitude_shannon_entropy(sigs["Toe_R"])
    sha_8ch = np.sort([amplitude_shannon_entropy(sensors_l[:, k]) for k in range(8)] + [
        amplitude_shannon_entropy(sensors_r[:, k]) for k in range(8)
    ])

    return {
        "shannon_amp_uni": float(np.nanmean([sha_l, sha_r])),
        "shannon_amp_uni_max": float(np.nanmax([sha_l, sha_r])),
        "shannon_amp_net": amplitude_shannon_entropy(sigs["Net"]),
        "shannon_amp_heel": float(np.nanmean([sha_hl, sha_hr])),
        "shannon_amp_heel_max": float(np.nanmax([sha_hl, sha_hr])),
        "shannon_amp_mid": float(np.nanmean([sha_ml, sha_mr])),
        "shannon_amp_mid_max": float(np.nanmax([sha_ml, sha_mr])),
        "shannon_amp_fore": float(np.nanmean([sha_fl, sha_fr])),
        "shannon_amp_fore_max": float(np.nanmax([sha_fl, sha_fr])),
        "shannon_amp_fore_to_heel": safe_ratio(float(np.nanmean([sha_fl, sha_fr])), float(np.nanmean([sha_hl, sha_hr]))),
        "shannon_amp_fore_si": symmetry_index(sha_fl, sha_fr),
        "shannon_amp_toe": float(np.nanmean([sha_tl, sha_tr])),
        "shannon_amp_8ch_mean": float(np.nanmean(sha_8ch)),
        "shannon_amp_8ch_max": float(sha_8ch[-1]),
        "shannon_amp_8ch_2ndmax": float(sha_8ch[-2]),
        "shannon_mi_lr": mi_lr,
        "shannon_cond_lr": cond_lr,
        "shannon_mi_heel_lr": mi_hlr,
        "shannon_mi_mid_lr": mi_mlr,
        "shannon_mi_fore_lr": mi_flr,
        "shannon_mi_hf_mean": float(np.nanmean([mi_hf_l, mi_hf_r])),
        "shannon_mi_hf_max": float(np.nanmax([mi_hf_l, mi_hf_r])),
        "shannon_cond_hf_max": float(np.nanmax([cond_hf_l, cond_hf_r])),
        "shannon_mi_hm_mean": float(np.nanmean([mi_hm_l, mi_hm_r])),
        "shannon_cond_hm_max": float(np.nanmax([cond_hm_l, cond_hm_r])),
        "shannon_mi_mf_mean": float(np.nanmean([mi_mf_l, mi_mf_r])),
        "shannon_cond_mf_max": float(np.nanmax([cond_mf_l, cond_mf_r])),
        "shannon_mi_medlat": float(np.nanmean([mi_medlat_l, mi_medlat_r])),
        "sampen_uni": mse1_uni,
        "sampen_net": se_net,
        "sampen_diff": se_diff,
        "sampen_heel": float(np.nanmean([se_hl, se_hr])),
        "sampen_mid": float(np.nanmean([se_ml, se_mr])),
        "sampen_mid_max": float(np.nanmax([se_ml, se_mr])),
        "sampen_fore": float(np.nanmean([se_fl, se_fr])),
        "sampen_fore_max": float(np.nanmax([se_fl, se_fr])),
        "sampen_si_pct": symmetry_index(se_l, se_r),
        "mse_s2_uni": mse2_uni,
        "mse_s3_uni": mse3_uni,
        "mse_s4_uni": mse4_uni,
        "mse_ci_uni": float(np.nansum([mse1_uni, mse2_uni, mse3_uni, mse4_uni])),
        "mse_slope_uni": float(mse4_uni - mse1_uni) if (not np.isnan(mse4_uni) and not np.isnan(mse1_uni)) else np.nan,
        "mse_s2_net": mse2_net,
        "mse_s3_net": mse3_net,
        "mse_s4_net": mse4_net,
        "mse_ci_net": float(np.nansum([se_net, mse2_net, mse3_net, mse4_net])),
        "fuzzyen_uni": float(np.nanmean([fe_l, fe_r])),
        "fuzzyen_net": fe_net,
        "fuzzyen_diff": fe_diff,
        "fuzzyen_heel": float(np.nanmean([fe_hl, fe_hr])),
        "fuzzyen_mid": float(np.nanmean([fe_ml, fe_mr])),
        "fuzzyen_mid_max": float(np.nanmax([fe_ml, fe_mr])),
        "fuzzyen_fore": float(np.nanmean([fe_fl, fe_fr])),
        "permen_uni_d1": float(np.nanmean([permutation_entropy(s_l, 4, 1), permutation_entropy(s_r, 4, 1)])),
        "permen_uni_d2": float(np.nanmean([permutation_entropy(s_l, 4, 2), permutation_entropy(s_r, 4, 2)])),
        "permen_uni_d4": float(np.nanmean([permutation_entropy(s_l, 4, 4), permutation_entropy(s_r, 4, 4)])),
        "permen_uni_d8": float(np.nanmean([permutation_entropy(s_l, 4, 8), permutation_entropy(s_r, 4, 8)])),
        "permen_net_d1": permutation_entropy(s_net, 4, 1),
        "permen_net_d2": permutation_entropy(s_net, 4, 2),
        "permen_net_d4": permutation_entropy(s_net, 4, 4),
        "permen_diff_d2": permutation_entropy(s_diff, 4, 2),
        "permen_heel_d2": float(np.nanmean([permutation_entropy(s_hl, 4, 2), permutation_entropy(s_hr, 4, 2)])),
        "permen_mid_d2": float(np.nanmean([permutation_entropy(s_ml, 4, 2), permutation_entropy(s_mr, 4, 2)])),
        "permen_fore_d2": float(np.nanmean([permutation_entropy(s_fl, 4, 2), permutation_entropy(s_fr, 4, 2)])),
        "permen_8ch_min": float(np.nanmin(pe_8ch)),
        "permen_8ch_max": float(np.nanmax(pe_8ch)),
        "permen_deriv_d1": float(np.nanmean([
            permutation_entropy(prep_fixed(sigs["dL"]), 4, 1),
            permutation_entropy(prep_fixed(sigs["dR"]), 4, 1),
        ])),
    }


def extract_baseline_mechanical(
    time_arr: np.ndarray, total_l: np.ndarray, total_r: np.ndarray, force_thresh: float = 25.0
) -> Dict[str, float]:
    dt = float(np.median(np.diff(time_arr))) if len(time_arr) > 1 else 0.01
    duration = float(time_arr[-1] - time_arr[0]) if len(time_arr) > 1 else 0.0

    def clean_mask(mask: np.ndarray, min_samp: int = 8) -> np.ndarray:
        c = mask.copy().astype(bool)
        for _ in range(2):
            ch = np.diff(c.astype(int), prepend=int(c[0]), append=int(c[-1]))
            bounds = np.concatenate(([0], np.where(ch != 0)[0], [len(c)]))
            for i in range(len(bounds) - 1):
                s, e = bounds[i], bounds[i + 1]
                if (e - s) < min_samp and s > 0 and e < len(c):
                    c[s:e] = c[s - 1]
        return c

    st_l = clean_mask(total_l >= force_thresh)
    st_r = clean_mask(total_r >= force_thresh)

    def phase_stats(st: np.ndarray):
        tr = np.diff(st.astype(int))
        hs = np.where(tr == 1)[0] + 1
        pts = np.where(tr != 0)[0] + 1
        bounds = np.concatenate(([0], pts, [len(st)]))
        sw_d, st_d = [], []
        for i in range(1, len(bounds) - 2):
            dur = (bounds[i + 1] - bounds[i]) * dt
            if 0.15 <= dur <= 2.2:
                (st_d if st[bounds[i]] else sw_d).append(dur)
        strides = np.diff(time_arr[hs])
        strides = strides[(strides >= 0.45) & (strides <= 2.2)]

        def mad_clean(a):
            a = np.asarray(a, dtype=float)
            if len(a) < 6:
                return a
            a = a[1:-1]
            med = np.median(a)
            rsig = 1.4826 * np.median(np.abs(a - med))
            if rsig > 1e-6:
                cl = a[np.abs(a - med) <= 3.0 * rsig]
                if len(cl) >= 3:
                    return cl
            return a

        return mad_clean(sw_d), mad_clean(st_d), mad_clean(strides), len(hs)

    sw_l, st_l_d, str_l, n_hs_l = phase_stats(st_l)
    sw_r, st_r_d, str_r, n_hs_r = phase_stats(st_r)

    def cv(a):
        return float(100.0 * np.std(a, ddof=1) / np.mean(a)) if len(a) > 1 and np.mean(a) > 0 else np.nan

    sw_l_m = float(np.mean(sw_l)) if len(sw_l) else np.nan
    sw_r_m = float(np.mean(sw_r)) if len(sw_r) else np.nan
    st_l_m = float(np.mean(st_l_d)) if len(st_l_d) else np.nan
    st_r_m = float(np.mean(st_r_d)) if len(st_r_d) else np.nan

    return {
        "base_cadence_spm": float(((n_hs_l + n_hs_r) / duration) * 60.0) if duration > 0 else np.nan,
        "base_swing_time_mean_s": float(np.nanmean([sw_l_m, sw_r_m])),
        "base_stance_time_mean_s": float(np.nanmean([st_l_m, st_r_m])),
        "base_double_support_pct": float(100.0 * np.mean(st_l & st_r)),
        "base_stride_time_cv_pct": float(np.nanmean([cv(str_l), cv(str_r)])),
        "base_swing_symmetry_pct": symmetry_index(sw_l_m, sw_r_m),
    }


def process_single_file(fpath: str) -> Optional[Dict[str, object]]:
    try:
        df = load_gait_file(fpath)
        if len(df) < 500:
            return None
        meta = parse_filename_metadata(fpath)
        time_arr = df["Time"].to_numpy(dtype=float)
        dt = float(np.median(np.diff(time_arr))) if len(time_arr) > 1 else 0.01
        fs = 1.0 / dt if dt > 0 else SAMPLING_RATE_HZ

        total_l = df["Total_L"].to_numpy(dtype=float)
        total_r = df["Total_R"].to_numpy(dtype=float)
        raw_l = df[["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]].to_numpy(dtype=float)
        raw_r = df[["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]].to_numpy(dtype=float)

        n_trim = int(round(2.0 * fs))
        sl = slice(n_trim, -n_trim) if (len(total_l) > int(12.0 * fs) and len(total_l) > 2 * n_trim + 100) else slice(None)

        L, R = total_l[sl], total_r[sl]
        sens_l, sens_r = raw_l[sl, :], raw_r[sl, :]

        sigs = {
            "L": L, "R": R, "Net": L + R, "Diff": L - R,
            "Heel_L": sens_l[:, 0] + sens_l[:, 1] + sens_l[:, 2],
            "Heel_R": sens_r[:, 0] + sens_r[:, 1] + sens_r[:, 2],
            "RearHeel_L": sens_l[:, 0], "RearHeel_R": sens_r[:, 0],
            "Mid_L": sens_l[:, 3] + sens_l[:, 4], "Mid_R": sens_r[:, 3] + sens_r[:, 4],
            "Fore_L": sens_l[:, 5] + sens_l[:, 6] + sens_l[:, 7],
            "Fore_R": sens_r[:, 5] + sens_r[:, 6] + sens_r[:, 7],
            "Toe_L": sens_l[:, 7], "Toe_R": sens_r[:, 7],
            "Med_L": sens_l[:, 2] + sens_l[:, 4] + sens_l[:, 6],
            "Med_R": sens_r[:, 2] + sens_r[:, 4] + sens_r[:, 6],
            "Lat_L": sens_l[:, 1] + sens_l[:, 3] + sens_l[:, 5],
            "Lat_R": sens_r[:, 1] + sens_r[:, 3] + sens_r[:, 5],
            "dL": np.diff(L), "dR": np.diff(R), "dNet": np.diff(L + R),
        }

        f1_sh = extract_fourier_and_shannon_spectral(sigs, sens_l, sens_r, fs=fs)
        f2_ac = extract_autocorr_and_xcorr(sigs, sens_l, sens_r, f0_hz=f1_sh["fft_f0_Hz"], fs=fs)
        f3_te = extract_time_entropy_features(sigs, sens_l, sens_r, fs=fs)
        base = extract_baseline_mechanical(time_arr, total_l, total_r)

        return {
            **meta,
            "duration_s": float(time_arr[-1] - time_arr[0]),
            **f1_sh,
            **f2_ac,
            **f3_te,
            **base,
        }
    except Exception as exc:
        print(f"  [BŁĄD] {os.path.basename(fpath)}: {exc}")
        return None


def main():
    script_dir = Path(__file__).resolve().parent
    default_out = str(script_dir.parent / "results")
    parser = argparse.ArgumentParser(description="Ekstrakcja i cache cech DSP v4 (O!Matko).")
    parser.add_argument("--dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=default_out)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data_dir, sensor_files = find_sensor_files(args.dir)
    print(f"[INFO] Katalog danych: {data_dir} | Pliki .txt: {len(sensor_files)}")

    t0 = time.time()
    results = Parallel(n_jobs=args.n_jobs, prefer="processes")(
        delayed(process_single_file)(fp) for fp in sensor_files
    )
    records = [r for r in results if r is not None]
    df = pd.DataFrame(records)
    elapsed = time.time() - t0

    meta_cols = ["filepath", "filename", "study_code", "group_code", "group_label", "target", "subject_id", "walk_number", "duration_s"]
    base_cols = [c for c in df.columns if c.startswith("base_")]
    math_cols = [c for c in df.columns if c not in meta_cols and c not in base_cols]

    f1_cols = [c for c in math_cols if c.startswith(("fft_", "stft_"))]
    f2_cols = [c for c in math_cols if c.startswith(("ac_", "xc_"))]
    f3_cols = [c for c in math_cols if c.startswith(("shannon_", "sampen_", "mse_", "fuzzyen_", "permen_"))]

    parquet_path = os.path.join(args.out_dir, "features_cache.parquet")
    csv_path = os.path.join(args.out_dir, "features_cache.csv")
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    print(f"[OK] Ekstrakcja v4 zakończona w {elapsed:.2f} s")
    print(f"     Nagrania: {len(df)} | Pacjenci: {df['subject_id'].nunique()} "
          f"| Zdrowi: {(df['target'] == 0).sum()} | PD: {(df['target'] == 1).sum()}")
    print(f"     Cechy matematyczne: {len(math_cols)} "
          f"(F1 Fourier/STFT: {len(f1_cols)}, F2 Autokorelacja/XCorr: {len(f2_cols)}, "
          f"F3 Entropia Shannona/Czasowa: {len(f3_cols)}) + Baseline: {len(base_cols)}")
    nans = df[math_cols].isna().sum()
    nans = nans[nans > 0]
    print(f"     Braki NaN: {len(nans)} kolumn" + (f" (max={nans.max()})" if len(nans) else " — ZERO braków!"))


if __name__ == "__main__":
    main()
