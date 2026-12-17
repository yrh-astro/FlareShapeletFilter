import os
import pickle
import numpy as np
from config import CFG
import pandas as pd
from scipy.interpolate import interp1d
from statsmodels.nonparametric.smoothers_lowess import lowess



def remove_duplicates(times, flux, err=None):

    df = pd.DataFrame({"t": times, "f": flux})
    if err is not None:
        df["e"] = err
    df = df.groupby("t", as_index=False).mean()
    if err is not None:
        return df["t"].values, df["f"].values, df["e"].values
    return df["t"].values, df["f"].values


def merge_close_mjd(times, flux, err=None, threshold=0.2):

    times, flux = np.asarray(times), np.asarray(flux)
    merged_t, merged_f, merged_e = [], [], []
    i = 0
    while i < len(times):
        j = i
        while j + 1 < len(times) and times[j + 1] - times[i] < threshold:
            j += 1
        seg_t, seg_f = times[i:j + 1], flux[i:j + 1]

        if err is not None:
            seg_e = np.asarray(err[i:j + 1])
            w = 1.0 / (seg_e ** 2 + 1e-12)
            f_avg = (seg_f * w).sum() / w.sum()
            e_avg = 1.0 / np.sqrt(w.sum())
            merged_e.append(e_avg)
        else:
            f_avg = seg_f.mean()
        merged_t.append(seg_t.mean())
        merged_f.append(f_avg)
        i = j + 1
    if err is not None:
        return np.array(merged_t), np.array(merged_f), np.array(merged_e)
    return np.array(merged_t), np.array(merged_f)


def sliding_window_outlier_removal(times, flux, window_size=7, threshold=1.0):

    flux = np.asarray(flux).copy()
    n = len(flux)
    keep = np.ones(n, bool)
    h = window_size // 2
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        win = flux[lo:hi]
        med = np.median(win)
        mad = 1.4826 * np.median(np.abs(win - med)) + 1e-9
        if abs(flux[i] - med) > threshold * mad:
            keep[i] = False
    return times[keep], flux[keep]


def lowess_trend(t_obs, f_obs, frac=0.25):

    sm = lowess(f_obs, t_obs, frac=frac, return_sorted=False)
    return np.asarray(sm)


def fill_gaps_with_trend(t_grid, f_grid, obs_mask, frac=0.25, rng=None):
    """Linear gap filling exactly as described.

    - each interior gap is filled by linear interpolation between the nearest
      observed epochs before and after the gap;
    - interpolation residuals are leave-one-out linear residuals at interior
      observed epochs;
    - sigma = 1.4826 * MAD(residuals);
    - add Gaussian noise with standard deviation 1.0 * sigma.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    t_obs_g = np.asarray(t_grid[obs_mask], dtype=float)
    f_obs_g = np.asarray(f_grid[obs_mask], dtype=float)

    # Leave-one-out linear interpolation residuals at interior observed epochs.
    residuals = []
    if len(t_obs_g) >= 3:
        for k in range(1, len(t_obs_g) - 1):
            y_lin = np.interp(
                t_obs_g[k],
                [t_obs_g[k - 1], t_obs_g[k + 1]],
                [f_obs_g[k - 1], f_obs_g[k + 1]],
            )
            residuals.append(float(f_obs_g[k] - y_lin))
    residuals = np.asarray(residuals, dtype=float)
    if residuals.size:
        mad = np.median(np.abs(residuals - np.median(residuals)))
        sigma = 1.4826 * mad
    else:
        sigma = np.nan
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = max(1e-6, 0.1 * np.std(f_obs_g))
    noise_sigma = NOISE_SIGMA_MULT * sigma

    out = f_grid.copy()
    is_syn = ~obs_mask

    obs_idx = np.where(obs_mask)[0]
    if obs_idx.size:
        first_obs, last_obs = int(obs_idx[0]), int(obs_idx[-1])
        edge = (np.arange(len(t_grid)) < first_obs) | (np.arange(len(t_grid)) > last_obs)
        if edge.any():
            # Edge regions are not gaps between two observed epochs.
            out[edge] = float(np.median(f_obs_g))
            is_syn[edge] = False

    gap_idx = np.where(is_syn)[0]
    if gap_idx.size:
        fill = np.interp(t_grid[gap_idx], t_obs_g, f_obs_g)
        fill = fill + rng.normal(0.0, noise_sigma, gap_idx.size)
        out[gap_idx] = fill

    return out, is_syn

def preserve_peaks_resample(t_obs, f_obs, t_grid, peak_sigma=3.0, rng=None):


    rng = rng if rng is not None else np.random.default_rng(0)
    n = len(t_grid)
    out = np.zeros(n, dtype=float)
    mask = np.zeros(n, dtype=bool)
    dt = t_grid[1] - t_grid[0]
    for g in range(n):
        lo = t_grid[g] - dt / 2
        hi = t_grid[g] + dt / 2
        sel = (t_obs >= lo) & (t_obs < hi)
        if not sel.any():
            continue
        peak_sel = sel & (np.abs(t_obs - t_grid[g]) <= peak_sigma * dt)
        fs = f_obs[peak_sel] if peak_sel.any() else f_obs[sel]
        out[g] = fs.min()
        mask[g] = True
    return out, mask


def to_input_mag(mag):


    mag = np.asarray(mag, dtype=float)
    v = mag.max() - mag
    return v


def pipeline_raw_to_input(t_obs, f_obs, e_obs, t_grid,
                          frac=0.25, gap_threshold=300.0, local_k=20,
                          peak_sigma=3.0, merge_threshold=0.2,
                          outlier_window=7, outlier_threshold=1.0,
                          fill_err_scale=5.0, rng=None, fill_err=None,
                          fill_edges=True):


    rng = rng if rng is not None else np.random.default_rng(0)


    t_obs, f_obs, e_obs = remove_duplicates(t_obs, f_obs, e_obs)
    t_obs, f_obs, e_obs = merge_close_mjd(t_obs, f_obs, e_obs,
                                          threshold=merge_threshold)
    order = np.argsort(t_obs)
    t_obs, f_obs, e_obs = t_obs[order], f_obs[order], e_obs[order]

    f_grid, obs_mask = preserve_peaks_resample(t_obs, f_obs, t_grid,
                                               peak_sigma=peak_sigma, rng=rng)

    if len(obs_mask) > 2:
        # Keep the boundary slots observed for full 0--2000 day coverage.
        obs_mask[0] = True
        obs_mask[-1] = True

    f_filled, is_syn = fill_gaps_with_trend(t_grid, f_grid, obs_mask,
                                            frac=frac, rng=rng)

    v = to_input_mag(f_filled)

    e_grid = np.zeros(len(t_grid), dtype=float)
    obs_idx = np.where(obs_mask)[0]

    dt = t_grid[1] - t_grid[0]
    for g in range(len(t_grid)):
        if not obs_mask[g]:
            continue
        lo = t_grid[g] - dt / 2
        hi = t_grid[g] + dt / 2
        sel = (t_obs >= lo) & (t_obs < hi)
        e_grid[g] = e_obs[sel].mean() if sel.any() else np.nan
    e_grid = np.nan_to_num(e_grid, nan=np.nanmedian(e_grid[e_grid > 0]) if (e_grid > 0).any() else 0.05)

    fill_idx = np.where(is_syn)[0]

    target_idx = np.where(~obs_mask)[0] if fill_err is not None else fill_idx
    if target_idx.size:
        if fill_err is not None:
            fe = np.asarray(fill_err, dtype=float)
            if fe.ndim == 0:
                e_grid[target_idx] = float(fe)
            elif fe.size == len(e_grid):
                e_grid[target_idx] = fe[target_idx]
            elif fe.size == target_idx.size:
                e_grid[target_idx] = fe
            else:
                raise ValueError(f"fill_err size {fe.size} does not match grid/fill")
        else:
            obs_idx = np.where(obs_mask)[0]
            if obs_idx.size:
                e_grid[fill_idx] = np.interp(fill_idx, obs_idx, e_grid[obs_idx])

    e_grid = np.clip(e_grid, 0.0, 0.3)
    if not fill_edges:
        obs_idx = np.where(obs_mask)[0]
        if len(obs_idx) >= 2:
            first, last = int(obs_idx[0]), int(obs_idx[-1])
            if first > 0:
                v[:first] = 0.0
                e_grid[:first] = 0.0
            if last + 1 < len(t_grid):
                v[last + 1:] = 0.0
                e_grid[last + 1:] = 0.0
    mask_out = obs_mask.astype(float)
    X = np.stack([v, e_grid, mask_out]).astype(np.float32)
    return X


def load_real_csv_to_input(csv_path, t_grid, band="zg", return_meta=False, **kw):


    df = pd.read_csv(csv_path)
    df_all = df.copy()
    cols = {c.lower(): c for c in df.columns}


    bkey = None
    for k in ["filtercode", "filter", "band"]:
        if k in cols:
            bkey = cols[k]
            break
    if bkey is not None:
        vals = (df[bkey].astype(str).str.lower()
                .str.replace("ztf-", "", regex=False)
                .str.replace("_", "", regex=False)
                .str.strip())
        want = str(band).lower()[-1]
        mask = vals.str[-1] == want
        if not mask.any():
            raise ValueError(f"{csv_path}: no rows for band {band}")
        df = df[mask].copy()
        cols = {c.lower(): c for c in df.columns}

    for k in ["mjd", "time", "jd", "day", "t"]:
        if k in cols:
            t_col = cols[k]; break
    else:
        raise ValueError(f"{csv_path}: 找不到时间列 (mjd/time)")

    f_col = None
    for k in ["mag", "mag_corrected", "mag_psf", "flux"]:
        if k in cols:
            f_col = cols[k]; break
    if f_col is None:
        raise ValueError(f"{csv_path}: 找不到 mag/flux 列")
    t_obs = df[t_col].values.astype(float)

    t0 = np.nanmin(df_all[t_col].values.astype(float))
    t_obs = t_obs - t0
    f_raw = df[f_col].values.astype(float)
    is_flux = f_col.startswith("flux")
    if is_flux:

        flux = np.clip(f_raw, 1e-12, None)
        mag_obs = -2.5 * np.log10(flux)
        e_obs = None
        for k in ["magerr", "sigmag", "err", "sig", "magerr_psf"]:
            if k in cols:
                e_obs = df[cols[k]].values.astype(float)
                e_obs = (2.5 / np.log(10.0)) * e_obs / flux
                e_obs = np.asarray(e_obs, dtype=float)
                break
        if e_obs is None:
            raise ValueError(f"{csv_path}: missing magerr/error column")
    else:

        mag_obs = f_raw.astype(float)
        e_obs = None
        for k in ["magerr", "sigmag", "err", "sig", "magerr_psf"]:
            if k in cols:
                e_obs = df[cols[k]].values.astype(float)
                e_obs = np.asarray(e_obs, dtype=float)
                break
        if e_obs is None:
            raise ValueError(f"{csv_path}: missing magerr/error column")
    ok = (np.isfinite(t_obs) & np.isfinite(mag_obs) &
          np.isfinite(e_obs) & (e_obs > 0))
    rng = kw.get("rng", None) or np.random.default_rng(0)
    if ok.any():

        fill_err = rng.choice(e_obs[ok], size=len(t_grid), replace=True)
    else:
        fill_err = np.full(len(t_grid), 0.05)
    kw.setdefault("frac", CFG.REAL_TREND_FRAC)
    X = pipeline_raw_to_input(t_obs[ok], mag_obs[ok], e_obs[ok], t_grid, fill_err=fill_err, **kw)
    if return_meta:
        return X, {"n_valid": int(ok.sum()), "n_obs": int((X[2] > 0).sum())}
    return X

NOISE_SIGMA_MULT = 0

