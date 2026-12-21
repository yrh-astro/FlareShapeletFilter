import os

PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PACKAGE_ROOT, "data")
OUT_DIR = os.path.join(PACKAGE_ROOT, "outputs")


class CFG:
    BAND = None
    T_TOTAL = None
    CADENCE = None
    FIXED_DAYS_REAL = None
    MIN_REAL_POINTS = None
    DRW_LOG_SF_MEAN = None
    DRW_LOG_SF_STD = None
    DRW_LOG_TAU_MEAN = None
    DRW_LOG_TAU_STD = None
    FLARE_AMP_MIN = None
    FLARE_AMP_MAX = None
    FLARE_FWHM_MIN = None
    FLARE_FWHM_MAX = None
    TDE_ALPHA_PRIOR = None
    TDE_ALPHA_MEAN = None
    TDE_ALPHA_STD = None
    TDE_ALPHA_MIN = None
    TDE_ALPHA_MAX = None
    PEAK_MARGIN = None
    EDGE_PEAK_FRAC = None
    EDGE_PEAK_WINDOW = None
    CONTRAST_R_MIN = None
    BG_PCTL_LO = None
    BG_PCTL_HI = None
    MAX_REJECT_TRY = None
    BASE_MAG_MIN = None
    BASE_MAG_MAX = None
    SIGMA_MAX = None
    SIGMA_VS_MAG_CSV = None
    MAGERR_HIST_CSV = None
    COVERAGE_CACHE_CSV = None
    MASK_COVERAGE_MODE = None
    BIGGAP_PER_LC_CSV = None
    BIGGAP_WIDTH_CSV = None
    GAP_HIST_CSV = None
    NOISE_MODE = None
    NOISE_SCATTER = None
    ADD_NOISE = None
    GAP_SCALE = None
    MAX_GAP_DAYS = None
    MIN_SPAN_SLOTS = None
    FLARE_PROTECT_FWHM_FRAC = None
    GAP_PLACE_MAX_TRY = None
    TREND_FRAC = None
    REAL_TREND_FRAC = None
    GAP_FILL_THRESHOLD = None
    TREND_LOCAL_K = None
    PEAK_SIGMA = None
    MERGE_THRESHOLD = None
    OUTLIER_WINDOW = None
    OUTLIER_THRESHOLD = None
    FILL_ERR_SCALE = None
    N_PER_CLASS = None
    N_VAL_PER_CLASS = None
    N_TEST_PER_CLASS = None
    SEED = None
    SAMPLING_NPZ = None
    INPUT_CHANNELS = None
    NO_MASK = None
    NUM_SHAPELETS = None
    SHAPELET_MODE = None
    SHAPELET_FIXED_LENGTH = None
    SHAPELET_FIXED_COUNT = None
    SHAPELET_GROUPS = None
    SHAPELET_LENGTH = None
    SHAPELET_SCALES_DAYS = None
    D_GEN = None
    N_HEADS = None
    N_LAYERS = None
    NUM_CLASSES = None
    K_TOP = None
    DROPOUT = None
    BATCH_SIZE = None
    LR = None
    LAMBDA_PEAK = None
    EPOCHS = None
    PATIENCE = None

    @staticmethod
    def seq_len():
        import numpy as _np
        return len(_np.arange(0, CFG.T_TOTAL + CFG.CADENCE, CFG.CADENCE))


def finalize():
    CFG.GAP_SCALE = CFG.T_TOTAL / CFG.FIXED_DAYS_REAL
    if CFG.SHAPELET_MODE == "fixed":
        CFG.SHAPELET_GROUPS = [(CFG.SHAPELET_FIXED_LENGTH, CFG.SHAPELET_FIXED_COUNT)]
    else:
        CFG.SHAPELET_GROUPS = [(max(1, int(round(d / CFG.CADENCE))), 20) for d in CFG.SHAPELET_SCALES_DAYS]
    CFG.SHAPELET_LENGTH = CFG.SHAPELET_GROUPS[-1][0]
    return CFG
