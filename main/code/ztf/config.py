import os
PACKAGE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DIR = os.environ.get('FLARE_SIM_DATA_DIR', os.path.join(PACKAGE_ROOT, 'data'))
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')

class CFG:
    BAND = 'zg'
    T_TOTAL = 2416
    CADENCE = 3
    FIXED_DAYS_REAL = 2416.42
    MIN_REAL_POINTS = 131
    (DRW_LOG_SF_MEAN, DRW_LOG_SF_STD) = (-0.8, 0.2)
    (DRW_LOG_TAU_MEAN, DRW_LOG_TAU_STD) = (2.5, 0.3)
    (FLARE_AMP_MIN, FLARE_AMP_MAX) = (1.0, 2.5)
    (FLARE_FWHM_MIN, FLARE_FWHM_MAX) = (100, 1000)
    TDE_ALPHA_PRIOR = 'normal'
    (TDE_ALPHA_MEAN, TDE_ALPHA_STD) = (-5.0 / 3.0, 0.5)
    (TDE_ALPHA_MIN, TDE_ALPHA_MAX) = (-1.6666667, 0.0)
    PEAK_MARGIN = 300
    EDGE_PEAK_FRAC = 0.0
    EDGE_PEAK_WINDOW = 300.0
    CONTRAST_R_MIN = 2.0
    (BG_PCTL_LO, BG_PCTL_HI) = (5, 95)
    MAX_REJECT_TRY = 50
    (BASE_MAG_MIN, BASE_MAG_MAX) = (16.0, 21.0)
    SIGMA_MAX = 0.3
    SIGMA_VS_MAG_CSV = os.path.join(DATA_DIR, 'sigma_vs_mag.csv')
    MAGERR_HIST_CSV = os.path.join(DATA_DIR, 'magerr_hist_per_bin.csv')
    COVERAGE_CACHE_CSV = os.path.join(DATA_DIR, 'agn_coverage_cache.csv')
    MASK_COVERAGE_MODE = 'real'
    BIGGAP_PER_LC_CSV = os.path.join(DATA_DIR, 'biggap_per_lc.csv')
    BIGGAP_WIDTH_CSV = os.path.join(DATA_DIR, 'biggap_width_hist.csv')
    GAP_HIST_CSV = os.path.join(DATA_DIR, 'gap_hist.csv')
    NOISE_MODE = 'histogram'
    NOISE_SCATTER = True
    ADD_NOISE = True
    GAP_SCALE = T_TOTAL / FIXED_DAYS_REAL
    MAX_GAP_DAYS = 500
    MIN_SPAN_SLOTS = 600
    FLARE_PROTECT_FWHM_FRAC = 0.5
    GAP_PLACE_MAX_TRY = 50
    TREND_FRAC = 0.1
    REAL_TREND_FRAC = 0.05
    GAP_FILL_THRESHOLD = 300.0
    TREND_LOCAL_K = 20
    PEAK_SIGMA = 3.0
    MERGE_THRESHOLD = 0.2
    OUTLIER_WINDOW = 7
    OUTLIER_THRESHOLD = 1.0
    FILL_ERR_SCALE = 5.0
    N_PER_CLASS = 30000
    N_VAL_PER_CLASS = 6000
    N_TEST_PER_CLASS = 6000
    SEED = 202
    DATA_CACHE = os.environ.get('FLARE_TRAIN_CACHE')
    INPUT_CHANNELS = 3
    NO_MASK = False
    NUM_SHAPELETS = 60
    SHAPELET_MODE = 'multi'
    SHAPELET_FIXED_LENGTH = 333
    SHAPELET_FIXED_COUNT = 60
    SHAPELET_SCALES_DAYS = (20, 90, 267)
    D_GEN = 512
    N_HEADS = 4
    N_LAYERS = 1
    NUM_CLASSES = 3
    K_TOP = 5
    BATCH_SIZE = 512
    LR = 0.001
    LAMBDA_PEAK = 5.0
    EPOCHS = 60
    PATIENCE = 8
    MONITOR_FLARE_PKL = os.path.join(DATA_DIR, 'monitor_flares_1015.pkl')
    MONITOR_RANDOM_PKL = os.path.join(DATA_DIR, 'monitor_random_1015.pkl')
    SHAPES_CACHE = os.path.join(DATA_DIR, 'sim_cache_shapes.pkl')

    @staticmethod
    def seq_len():
        import numpy as _np
        return len(_np.arange(0, CFG.T_TOTAL + CFG.CADENCE, CFG.CADENCE))
if CFG.SHAPELET_MODE == 'fixed':
    CFG.SHAPELET_GROUPS = [(CFG.SHAPELET_FIXED_LENGTH, CFG.SHAPELET_FIXED_COUNT)]
else:
    CFG.SHAPELET_GROUPS = [(max(1, int(round(d / CFG.CADENCE))), 20) for d in CFG.SHAPELET_SCALES_DAYS]
CFG.SHAPELET_LENGTH = CFG.SHAPELET_GROUPS[-1][0]
