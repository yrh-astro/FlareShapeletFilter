# FlareShapeletFilter: final-1126 reproduction code

Code-only package for the final paper version: model construction, training,
simulation, cache builders, and the 155 AGN + 155 TDE TNS coordinate tables.

## Included

```text
src/regular/   regular-sampling 2-channel model, simulation, cache builder
src/ztf/       ZTF-sampling 3-channel model, simulation, training, cache builders
data/tns/      155 AGN + 155 TDE TNS coordinates
data/real_agn/ 4,649 non-flare real ZTF AGN coordinates
data/*.csv     empirical gap, coverage, and magerr distributions used by the simulator
configs/       reference values only (runtime settings live in src/*/config.py)
docs/          code map and simulation inputs
```

Not included: trained weights, simulated caches, real ZTF light-curve files,
result tables and figures.

## Environment

```bash
pip install -r requirements.txt
```

## Regular-sampling model

The regular-sampling model uses two channels: magnitude difference and a
binary observation mask (1 for real observations, 0 for seasonal gaps or
imputed positions). The simulation applies seasonal gaps (~80-day gaps every
400-day cycle) with peak protection around the flare maximum.

```bash
cd src/regular
python build_cache_2ch.py --out /path/to/regular_cache.pkl \
  --n-train 10000 --n-val 1000 --n-test 1000 \
  --amp-min 1.0 --amp-max 2.5 --alpha-prior normal
python model_2ch.py --cache /path/to/regular_cache.pkl \
  --epochs 200 --out /path/to/regular_model.pth
```

## ZTF-sampling model

The ZTF simulation reads the empirical gap, coverage, and magerr tables in
`data/`.

```bash
cd src/ztf
python build_alpha_normal_cache.py --out /path/to/all_sim_cache.pkl \
  --n-train 30000 --n-val 6000 --n-test 6000 \
  --amp-min 1.0 --amp-max 2.5 --alpha-prior normal --edge-peak-frac 0
python train.py --cache /path/to/all_sim_cache.pkl \
  --epochs 60 --out-dir /path/to/outputs
```

Optional v7 hard-negative cache (requires a real-evaluation `.npz` with ORD
groups and an initial model):

```bash
python build_v7_cache.py \
  --in-cache /path/to/all_sim_cache.pkl \
  --real-eval-cache /path/to/real_eval.npz \
  --init-model /path/to/init.pth \
  --out-cache /path/to/v7_cache.pkl
```

## Simulated + real model

```bash
cd src/ztf
python build_mixed_normal_real_cache.py \
  --normal-cache /path/to/all_sim_cache.pkl \
  --use-real \
  --real-agn data/real_agn/real_agn_4649.csv \
  --tns-agn data/tns/tns_155_agn.csv \
  --tns-tde data/tns/tns_155_tde.csv \
  --real-lc-dir /path/to/real_ztf_csv \
  --out /path/to/mixed_cache.pkl
python train.py --cache /path/to/mixed_cache.pkl \
  --init /path/to/init.pth --real-eval-cache /path/to/real_eval.npz
```

Real ZTF photometry is not redistributed. The coordinate tables in `data/`
allow users to rebuild the 155 AGN and 155 TDE selections once the public ZTF
light curves are available.

## Notes

- `configs/*.yaml` are reference snapshots; the executable settings are in
  `src/regular/model_2ch.py` (regular) and `src/ztf/config.py` (ZTF).
- `MONITOR_FLARE_PKL`, `MONITOR_RANDOM_PKL`, and `SHAPES_CACHE` in
  `src/ztf/config.py` are optional diagnostics; training continues if their
  files are absent.
- `data/agn_coverage_cache.csv` is the empirical ZTF coverage table used by
  the ZTF simulator.
- Both models use K=60 shapelets over 20/90/267 days (20 per scale),
  converted to grid steps using each model's cadence: regular (10 d) ->
  2/9/27 steps; ZTF (3 d) -> 7/30/89 steps. d_gen=512.
