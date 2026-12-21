import os
import pickle
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

from config import CFG
from trend_pipeline import pipeline_raw_to_input

ZP = 22.5
EMPIRICAL_DISTRIBUTIONS = Path(CFG.SAMPLING_NPZ)


def mag_to_flux(mag):
    return 10.0 ** (0.4 * (ZP - np.asarray(mag, dtype=float)))


def flux_to_mag(flux):
    return ZP - 2.5 * np.log10(np.maximum(np.asarray(flux, dtype=float), 1e-12))



_GLOBAL_SIM = None


class LightCurveSimulator:

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.t_grid = np.arange(0, cfg.T_TOTAL + cfg.CADENCE, cfg.CADENCE).astype(float)
        self.L = len(self.t_grid)
        self.fine_step = float(getattr(cfg, "DRW_FINE_STEP", 1.0))
        self.t_fine = np.arange(0.0, cfg.T_TOTAL + self.fine_step, self.fine_step)
        self.grid_idx = np.arange(0, self.t_fine.size, int(round(cfg.CADENCE / self.fine_step)))

        self._load_real_stats()
        self._load_empirical_distributions()
        self.last_raw = None


    def _load_real_stats(self):
        import pandas as pd
        c = self.cfg
        self.coverage_pts = None
        if os.path.exists(c.COVERAGE_CACHE_CSV):
            df = pd.read_csv(c.COVERAGE_CACHE_CSV)

            for col in ["coverage", "points", "n_points", "count"]:
                if col in df.columns:
                    self.coverage_pts = df[col].values.astype(float)
                    break
        self.gap_counts = None
        if os.path.exists(c.BIGGAP_PER_LC_CSV):
            _df = pd.read_csv(c.BIGGAP_PER_LC_CSV)
            if "biggap_count_per_lc" in _df.columns and "n_lightcurves" in _df.columns:
                _cnt = _df["biggap_count_per_lc"].values.astype(int)
                _w = np.clip(_df["n_lightcurves"].values, 1, None).astype(float)
                self.gap_counts = (_cnt, _w / _w.sum())
        self.gap_widths = None
        if os.path.exists(c.BIGGAP_WIDTH_CSV):
            df = pd.read_csv(c.BIGGAP_WIDTH_CSV)

            if "biggap_lo_day" in df.columns and "biggap_hi_day" in df.columns:
                cnt = df["count"].values.astype(float)
                mid = (df["biggap_lo_day"].values + df["biggap_hi_day"].values) / 2.0
                max_gap = float(getattr(c, "MAX_GAP_DAYS", 500.0))
                keep = mid <= max_gap
                mid, cnt = mid[keep], cnt[keep]
                self.gap_widths = None if len(mid) == 0 else np.repeat(mid, np.clip(cnt, 1, None).astype(int))

        self.magerr = None
        if os.path.exists(c.MAGERR_HIST_CSV):
            df = pd.read_csv(c.MAGERR_HIST_CSV)
            if "band" in df.columns:
                df = df[df["band"].astype(str).str.lower().str.strip() == str(c.BAND).lower()]
            if all(x in df.columns for x in ["mag_lo", "mag_hi", "err_lo", "err_hi", "count"]):
                self.magerr = df[["mag_lo", "mag_hi", "err_lo", "err_hi", "count"]].values.astype(float)
                self.magerr = self.magerr[self.magerr[:, 4] > 0]


    def _load_empirical_distributions(self):
        if not EMPIRICAL_DISTRIBUTIONS.exists():
            raise FileNotFoundError(
                f"missing empirical distributions: {EMPIRICAL_DISTRIBUTIONS}"
            )
        data = np.load(EMPIRICAL_DISTRIBUTIONS, allow_pickle=False)
        self.baseline_magnitudes = np.asarray(
            data["baseline_magnitudes"], dtype=float
        )
        self.empirical_mag_bins = np.asarray(data["mag_bins"], dtype=float)
        labels = [str(x) for x in data["mag_labels"]]
        self.empirical_magerr = [
            np.asarray(data[f"magerr_{label.replace('-', '_')}"], dtype=float)
            for label in labels
        ]
        if len(self.empirical_magerr) != len(self.empirical_mag_bins) - 1:
            raise ValueError("magnitude-error bins do not match their edges")
        if not np.isfinite(self.baseline_magnitudes).all():
            raise ValueError("baseline distribution contains non-finite values")
        if any(len(values) == 0 for values in self.empirical_magerr):
            raise ValueError("at least one magnitude-error bin is empty")


    def _sample_baseline_magnitude(self, rng):
        return float(rng.choice(self.baseline_magnitudes))


    def _sample_sigma(self, magnitude, rng):
        index = int(np.searchsorted(
            self.empirical_mag_bins, magnitude, side="right"
        ) - 1)
        index = int(np.clip(index, 0, len(self.empirical_magerr) - 1))
        return float(rng.choice(self.empirical_magerr[index]))


    def _sample_peak_time(self, rng):

        c = self.cfg
        if rng.random() < c.EDGE_PEAK_FRAC:
            if rng.random() < 0.5:
                return float(rng.uniform(c.CADENCE, c.EDGE_PEAK_WINDOW))
            return float(rng.uniform(c.T_TOTAL - c.EDGE_PEAK_WINDOW,
                                     c.T_TOTAL - c.CADENCE))
        return float(rng.uniform(c.PEAK_MARGIN, c.T_TOTAL - c.PEAK_MARGIN))


    def _one(self, cls_id, rng, seed=None):


        c = self.cfg
        t = self.t_grid
        L = self.L
        tau = 10 ** rng.normal(c.DRW_LOG_TAU_MEAN, c.DRW_LOG_TAU_STD)
        sf = 10 ** rng.normal(c.DRW_LOG_SF_MEAN, c.DRW_LOG_SF_STD)
        x = simulate_drw(t, tau, sf, rng)                                
        peak_norm = 0.0
        A = t_peak = fwhm = alpha = np.nan
        flare_flux_ratio = np.zeros_like(t, dtype=float)
        if cls_id != 0:
            A = rng.uniform(c.FLARE_AMP_MIN, c.FLARE_AMP_MAX)
            t_peak = self._sample_peak_time(rng)
            fwhm = rng.uniform(c.FLARE_FWHM_MIN, c.FLARE_FWHM_MAX)
            bg = np.percentile(x, c.BG_PCTL_HI) - np.percentile(x, c.BG_PCTL_LO)
            R = A / max(bg, 1e-6)
            if R < c.CONTRAST_R_MIN:
                return None
            if cls_id == 1:
                flare_flux_ratio = gaussian_flare(t, A, t_peak, fwhm)
            else:

                prior = str(getattr(c, "TDE_ALPHA_PRIOR", "normal")).lower()
                if prior == "uniform":
                    alpha = rng.uniform(c.TDE_ALPHA_MIN, c.TDE_ALPHA_MAX)
                else:
                    alpha = rng.normal(c.TDE_ALPHA_MEAN, c.TDE_ALPHA_STD)
                                                                        
                                                                         
                                
                    if alpha >= 0.0 or alpha > float(c.TDE_ALPHA_MAX):
                        return None
                flare_flux_ratio = tde_flare(t, A, t_peak, fwhm, alpha)
            peak_norm = t_peak / c.T_TOTAL

        base_mag = self._sample_baseline_magnitude(rng)
        baseline_flux = mag_to_flux(base_mag)
        drw_flux = mag_to_flux(base_mag + x)
        mag_true = flux_to_mag(drw_flux + baseline_flux * flare_flux_ratio)


        mask = np.zeros(L, bool)
        gap_spans = []
        if self.gap_widths is not None:
            n_gap = int(rng.choice(self.gap_counts[0], p=self.gap_counts[1])) if self.gap_counts is not None else int(rng.integers(3, 7))
            n_gap = int(np.clip(n_gap, 0, 30))
        else:
            n_gap = int(rng.integers(3, 7))
        pos = 0
        for i in range(n_gap * 2 + 1):
            if pos >= L: break
            if i % 2 == 0:
                if n_gap == 0:
                    w_obs = L - pos
                else:
                    w_obs = int(rng.uniform(60, 280) / c.CADENCE)
                w_obs = min(w_obs, L - pos)
                for g in range(pos, min(pos + w_obs, L)):
                                                                      
                                                                      
                    mask[g] = True
                pos += w_obs
            else:
                w_gap = max(2, int(rng.choice(self.gap_widths) / c.CADENCE))
                                                                           
                                                                              
                w_gap = min(w_gap, L - pos - 1)
                                                                             
                                                        
                if w_gap < 3:
                    continue
                gap_spans.append((pos, w_gap))
                pos += w_gap

        core = np.zeros(L, bool)

        obs_mask = mask.copy()

                                                                          
        if L > 2:
            obs_mask[0] = True
            obs_mask[-1] = True

        if getattr(c, "MASK_COVERAGE_MODE", "legacy") == "real" and self.coverage_pts is not None:
            target = int(self._sample_points(rng))
            cur = int(obs_mask.sum())
            if target < cur:
                removable = np.where(obs_mask & ~core)[0]
                n_drop = min(cur - target, len(removable))
                if n_drop > 0:
                    obs_mask[rng.choice(removable, n_drop, replace=False)] = False
            elif target > cur:
                idx = np.where(obs_mask)[0]
                if len(idx):
                    first, last = int(idx[0]), int(idx[-1])
                    extra = np.where((~obs_mask) & (np.arange(L) > first) & (np.arange(L) < last))[0]
                    need = min(target - cur, len(extra))
                    if need > 0:
                        obs_mask[extra[:need]] = True

        if obs_mask.sum() < c.MIN_REAL_POINTS:
            extra = np.where(~obs_mask)[0]
            extra = extra[(extra > 0) & (extra < L - 1)]
            need = c.MIN_REAL_POINTS - int(obs_mask.sum())
            obs_mask[extra[:need]] = True

        idx_obs = np.where(obs_mask)[0]
        if len(idx_obs) < 2 or int(idx_obs[-1] - idx_obs[0]) < int(getattr(c, "MIN_SPAN_SLOTS", 600)):
            return None

        if obs_mask.sum() < c.MIN_REAL_POINTS:
            extra = np.where(~obs_mask)[0]
            extra = extra[(extra > 0) & (extra < L - 1)]
            need = c.MIN_REAL_POINTS - int(obs_mask.sum())
            obs_mask[extra[:need]] = True

                                                                              
        if L > 2:
            obs_mask[0] = True
            obs_mask[-1] = True

                                                                           
                                                                            
        for _ in range(5):
            idx = np.where(obs_mask)[0]
            inside = np.zeros(L, bool)
            if len(idx) >= 2:
                inside[idx[0]:idx[-1] + 1] = True
            miss = (~obs_mask) & inside
            gi = np.where(miss)[0]
            if not gi.size:
                break
            changed = False
            for seg in np.split(gi, np.where(np.diff(gi) > 1)[0] + 1):
                if len(seg) < 3:
                    obs_mask[seg] = True
                    changed = True
            if not changed:
                break

                                                       
        gap_spans = []
        in_gap = False
        gap_start = 0
        for i in range(L):
            if not obs_mask[i] and not in_gap:
                gap_start = i
                in_gap = True
            elif obs_mask[i] and in_gap:
                gap_spans.append((gap_start, i - gap_start))
                in_gap = False
        if in_gap:
            gap_spans.append((gap_start, L - gap_start))

        if cls_id != 0:
            peak_idx = int(np.argmin(np.abs(t - t_peak)))
            if not obs_mask[peak_idx]:
                return None

        t_obs = t[obs_mask]
        mag_true_obs = mag_true[obs_mask]
        err_obs = np.array([self._sample_sigma(float(mm), rng) for mm in mag_true_obs], dtype=float)
        
                                             
        if c.ADD_NOISE:
            mag_obs = mag_true_obs + rng.normal(0, err_obs)
        else:
            mag_obs = mag_true_obs.copy()

        self.last_raw = {"t_obs": t_obs.copy(), "mag_obs": mag_obs.copy(),
                         "err_obs": err_obs.copy(), "base_mag": float(base_mag)}

                                                                     
                                                   
        from trend_pipeline import to_input_mag
        
                                                               
        v = to_input_mag(mag_true)
        
                                    
                                                                                  
        e_grid = np.zeros(len(t), dtype=float)
        e_grid[obs_mask] = err_obs
        fill_mask = ~obs_mask
        if fill_mask.any():
            e_grid[fill_mask] = rng.choice(err_obs, size=fill_mask.sum(), replace=True)
        e_grid = np.clip(e_grid, 0.0, 0.3)
        
                                     
        mask_out = obs_mask.astype(float)
        
        X = np.stack([v, e_grid, mask_out]).astype(np.float32)
        self.last_params = {
            "seed": None if seed is None else int(seed),
            "cls": int(cls_id),
            "tau": float(tau),
            "sf": float(sf),
            "A": float(A),
            "t_peak": float(t_peak),
            "fwhm": float(fwhm),
            "alpha": float(alpha),
            "base_mag": float(base_mag),
            "n_gap": int(len(gap_spans)),
            "gap_spans": [(int(s), int(w)) for s, w in gap_spans],
            "n_obs": int(obs_mask.sum()),
            "err_obs": np.asarray(err_obs, dtype=np.float32),
        }
        return X, peak_norm, base_mag


    def _sample_points(self, rng):

        c = self.cfg
        if self.coverage_pts is not None and len(self.coverage_pts):
            cov = rng.choice(self.coverage_pts)
            pts = int(round(cov * c.T_TOTAL))
        else:
            pts = int(self.L * rng.uniform(0.15, 0.45))
        return int(np.clip(pts, c.MIN_REAL_POINTS, self.L))


    def generate(self, n_per_class, seed=0):

        rng = np.random.default_rng(seed)
        L = self.L
        N = n_per_class * 3
        X = np.zeros((N, 3, L), dtype=np.float32)
        yc = np.zeros(N, dtype=np.int64)
        yp = np.zeros(N, dtype=np.float32)
        bm = np.zeros(N, dtype=np.float32)
        pars = [None]*N
        for c in (0, 1, 2):
            got = 0
            tries = 0
            while got < n_per_class:
                tries += 1
                if tries > n_per_class * 30:
                    raise RuntimeError(f"拒绝采样超限 class {c}")
                child_seed = int(rng.integers(0, 2**31 - 1))
                res = self._one(c, np.random.default_rng(child_seed), seed=child_seed)
                if res is None:
                    continue
                j = c * n_per_class + got
                X[j], yp[j], bm[j] = res
                yc[j] = c; pars[j] = self.last_params
                got += 1
        return X, yc, yp, bm, pars


    def generate_parallel(self, n_per_class, seed=0, workers=None):


        import multiprocessing as mp
        global _GLOBAL_SIM
        workers = workers or min(os.cpu_count() or 4, 16)
        chunks = [n_per_class // workers + (1 if i < n_per_class % workers else 0)
                  for i in range(workers)]
        seeds = [seed + i * 7919 for i in range(workers)]
        ctx = mp.get_context("fork")
        _GLOBAL_SIM = self
        with ctx.Pool(workers) as pool:
            results = pool.map(_generate_worker, list(zip(chunks, seeds)))
        X = np.concatenate([r[0] for r in results], axis=0)
        yc = np.concatenate([r[1] for r in results], axis=0)
        yp = np.concatenate([r[2] for r in results], axis=0)
        bm = np.concatenate([r[3] for r in results], axis=0)
        pars = sum([list(r[4]) for r in results], [])
        return X, yc, yp, bm, pars


def _generate_worker(args):

    n, s = args
    return _GLOBAL_SIM.generate(n, seed=s)


def _GLOBAL_SIM_holder():
    return _GLOBAL_SIM



def simulate_drw(t, tau, sf, rng):

    dt = t[1] - t[0]
    N = len(t)
    x = np.zeros(N)
    a = np.exp(-dt / tau)
    q = sf * np.sqrt(0.5 * (1 - a * a))
    for k in range(1, N):
        x[k] = a * x[k - 1] + rng.normal(0, q)
    return x


def simulate_drw_fine(t_fine, tau, sf, rng):






    dt = float(t_fine[1] - t_fine[0])
    a = float(np.exp(-dt / tau))
    q = float(sf * np.sqrt(0.5 * (1.0 - a * a)))
    eps = rng.normal(0.0, q, t_fine.size)
    eps[0] = 0.0
    return lfilter([1.0], [1.0, -a], eps)


def gaussian_flare(t, A, t_peak, fwhm):

    sigma = fwhm / 2.3548
    amplitude_ratio = 10.0 ** (0.4 * A) - 1.0
    return amplitude_ratio * np.exp(-0.5 * ((t - t_peak) / sigma) ** 2)


def tde_sigma_from_fwhm(fwhm, alpha):

    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError(f"fwhm must be positive, got {fwhm}")
    if not np.isfinite(alpha) or alpha >= 0:
        raise ValueError(f"alpha must be negative, got {alpha}")
    k = np.sqrt(2.0 * np.log(2.0)) + (2.0 ** (-1.0 / alpha) - 1.0)
    return float(fwhm) / float(k)


def tde_flare(t, A, t_peak, fwhm, alpha):

    sigma_t = tde_sigma_from_fwhm(fwhm, alpha)
    amplitude_ratio = 10.0 ** (0.4 * A) - 1.0
    out = np.empty_like(t, dtype=float)
    rise = t <= t_peak
    out[rise] = amplitude_ratio * np.exp(
        -0.5 * ((t[rise] - t_peak) / sigma_t) ** 2
    )
    dec = ~rise
    out[dec] = amplitude_ratio * (
        (t[dec] - t_peak + sigma_t) / sigma_t
    ) ** alpha
    return out




def _validate_cache(d, cfg):
    req = ["Xtr", "ytr_c", "ytr_p", "Xva", "yva_c", "yva_p",
           "Xte", "yte_c", "yte_p", "seq_len"]
    for k in req:
        if k not in d:
            raise ValueError(f"cache missing {k}")
    L = int(cfg.seq_len())
    for k in ["Xtr", "Xva", "Xte"]:
        A = np.asarray(d[k])
        if A.ndim != 3 or A.shape[1] != cfg.INPUT_CHANNELS or A.shape[2] != L:
            raise ValueError(f"cache {k} shape {A.shape}, expected [N,{cfg.INPUT_CHANNELS},{L}]")
    for k in ["ytr_c", "yva_c", "yte_c"]:
        y = np.asarray(d[k])
        if y.ndim != 1 or y.min() < 0 or y.max() >= cfg.NUM_CLASSES:
            raise ValueError(f"cache {k} label range invalid")
    for k in ["ytr_p", "yva_p", "yte_p"]:
        y = np.asarray(d[k])
        if y.ndim != 1 or not np.isfinite(y).all():
            raise ValueError(f"cache {k} peak labels invalid")
    if int(d["seq_len"]) != L:
        raise ValueError("cache seq_len mismatch")


def build_dataset(cfg=CFG, force=False):


    os.makedirs(os.path.dirname(cfg.DATA_CACHE) or '.', exist_ok=True)
    if os.path.exists(cfg.DATA_CACHE) and not force:
        print(f"[data] 读取缓存 {cfg.DATA_CACHE}")
        with open(cfg.DATA_CACHE, "rb") as f:
            d = pickle.load(f)
        try:
            _validate_cache(d, cfg)
            return d
        except Exception as e:
            print(f"[data] 缓存校验失败，重新生成: {e}")
    os.makedirs(os.path.dirname(cfg.DATA_CACHE) or '.', exist_ok=True)
    print("[data] 生成训练集 ...")
    sim = LightCurveSimulator(cfg)

    Xtr, ytr_c, ytr_p, btr = sim.generate_parallel(cfg.N_PER_CLASS, seed=cfg.SEED)
    Xva, yva_c, yva_p, bva = sim.generate(cfg.N_VAL_PER_CLASS, seed=cfg.SEED + 1)
    Xte, yte_c, yte_p, bte = sim.generate(cfg.N_TEST_PER_CLASS, seed=cfg.SEED + 2)


    if os.path.exists(cfg.SHAPES_CACHE):
        with open(cfg.SHAPES_CACHE, "rb") as _f:
            _sh = pickle.load(_f)
        _n = len(_sh["X"])
        Xtr = np.concatenate([Xtr, _sh["X"].astype(np.float32)], axis=0)
        ytr_c = np.concatenate([ytr_c, _sh["yc"].astype(np.int64)])
        ytr_p = np.concatenate([ytr_p, _sh["yp"].astype(np.float32)])
        print(f"[data] ★附加新形态数据 {_n} 条（类别 "
              f"{np.bincount(_sh['yc']).tolist()}）→ 训练集 {len(Xtr)} 条", flush=True)
    d = dict(Xtr=Xtr, ytr_c=ytr_c, ytr_p=ytr_p,
             Xva=Xva, yva_c=yva_c, yva_p=yva_p,
             Xte=Xte, yte_c=yte_c, yte_p=yte_p,
             seq_len=cfg.seq_len(), btr=btr, bva=bva, bte=bte)
    with open(cfg.DATA_CACHE, "wb") as f:
        pickle.dump(d, f)
    print(f"[data] 缓存已保存: {cfg.DATA_CACHE}")
    return d
