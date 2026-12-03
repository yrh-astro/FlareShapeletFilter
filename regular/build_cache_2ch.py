import argparse
import os
import pickle

import numpy as np

from data_generation import generate_three_class_light_curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--t-total", type=float, default=2000)
    ap.add_argument("--cadence", type=float, default=10)
    ap.add_argument("--amp-min", type=float, default=1.0)
    ap.add_argument("--amp-max", type=float, default=2.5)
    ap.add_argument("--fwhm-min", type=float, default=100)
    ap.add_argument("--fwhm-max", type=float, default=1000)
    ap.add_argument("--alpha-prior", choices=["normal", "uniform"], default="normal")
    ap.add_argument("--alpha-mean", type=float, default=-5.0 / 3.0)
    ap.add_argument("--alpha-std", type=float, default=0.5)
    ap.add_argument("--alpha-min", type=float, default=-5.0 / 3.0)
    ap.add_argument("--alpha-max", type=float, default=0.0)
    ap.add_argument("--peak-margin", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=202)
    a = ap.parse_args()

    n_per_class = a.n_train + a.n_val + a.n_test
    X, mask, y, p = generate_three_class_light_curves(
        n_per_class,
        T_total=a.t_total,
        cadence=a.cadence,
        amp_min=a.amp_min,
        amp_max=a.amp_max,
        fwhm_min=a.fwhm_min,
        fwhm_max=a.fwhm_max,
        alpha_prior=a.alpha_prior,
        alpha_mean=a.alpha_mean,
        alpha_std=a.alpha_std,
        alpha_min=a.alpha_min,
        alpha_max=a.alpha_max,
        peak_margin=a.peak_margin,
        seed=a.seed,
    )
    X = np.asarray(X, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    X = np.concatenate([X, mask[:, None, :]], axis=1)

    parts = {"tr": [], "va": [], "te": []}
    for c in (0, 1, 2):
        idx = np.where(y == c)[0]
        parts["tr"].append(idx[:a.n_train])
        parts["va"].append(idx[a.n_train:a.n_train + a.n_val])
        parts["te"].append(idx[a.n_train + a.n_val:a.n_train + a.n_val + a.n_test])

    out = {"seq_len": int(X.shape[-1])}
    for split, chunks in parts.items():
        ii = np.concatenate(chunks)
        rng = np.random.default_rng(a.seed)
        rng.shuffle(ii)
        out["X" + split] = X[ii]
        out["y" + split + "_c"] = np.asarray(y)[ii].astype(np.int64)
        out["y" + split + "_p"] = np.asarray(p)[ii].astype(np.float32)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(out, f, protocol=4)
    print("saved", a.out)
    for k in ("tr", "va", "te"):
        print(k, out["X" + k].shape)


if __name__ == "__main__":
    main()
