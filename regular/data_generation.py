import numpy as np


def simulate_drw(t, mu, tau, sf_inf):
    dt = np.diff(t)
    n = len(t)
    x = np.zeros(n)
    x[0] = mu
    for i in range(1, n):
        a = np.exp(-dt[i - 1] / tau)
        mean = a * x[i - 1] + mu * (1 - a)
        var = 0.5 * sf_inf ** 2 * (1 - np.exp(-2 * dt[i - 1] / tau))
        x[i] = np.random.normal(mean, np.sqrt(var))
    return x


def inject_gaussian_flare(t, x, a, t_peak, fwhm):
    sigma = fwhm / 2.355
    return x + a * np.exp(-0.5 * ((t - t_peak) / sigma) ** 2)


def inject_tde_flare(t, x, a, t0, fwhm, alpha):
    sigma_t = fwhm / 10.0
    flare = np.empty_like(t, dtype=float)
    rise = t <= t0
    flare[rise] = a * np.exp(-0.5 * ((t[rise] - t0) / sigma_t) ** 2)
    dec = ~rise
    flare[dec] = a * ((t[dec] - t0 + sigma_t) / sigma_t) ** alpha
    return x + flare


def seasonal_mask(t, t_peak=None, peak_protect=100.0):
    mask = np.ones(len(t), dtype=np.float32)
    for start in range(0, int(t[-1]) + 1, 400):
        lo, hi = start + 160, start + 240
        mask[(t >= lo) & (t < hi)] = 0.0
    if t_peak is not None:
        mask[np.abs(t - t_peak) <= peak_protect] = 1.0
    return mask


def generate_three_class_light_curves(
    num_per_class,
    T_total=2000,
    cadence=10,
    amp_min=1.0,
    amp_max=2.5,
    fwhm_min=100,
    fwhm_max=1000,
    alpha_prior="normal",
    alpha_mean=-5.0 / 3.0,
    alpha_std=0.5,
    alpha_min=-5.0 / 3.0,
    alpha_max=0.0,
    peak_margin=300.0,
    seed=None,
):
    if seed is not None:
        np.random.seed(int(seed))

    t = np.arange(0, T_total + cadence, cadence)
    x_all, y_class, y_peak, masks = [], [], [], []

    def drw():
        sf = 10 ** np.random.normal(-0.8, 0.2)
        tau = 10 ** np.random.normal(2.5, 0.3)
        curve = simulate_drw(t, 0.0, tau, sf)
        return curve - np.mean(curve)

    for _ in range(num_per_class):
        curve = drw()
        x_all.append(curve.reshape(1, -1))
        masks.append(seasonal_mask(t))
        y_class.append(0)
        y_peak.append(0.0)

    for _ in range(num_per_class):
        curve = drw()
        a = np.random.uniform(amp_min, amp_max)
        fwhm = np.random.uniform(fwhm_min, fwhm_max)
        t_peak = np.random.uniform(peak_margin, T_total - peak_margin)
        curve = inject_gaussian_flare(t, curve, a, t_peak, fwhm)
        x_all.append(curve.reshape(1, -1))
        masks.append(seasonal_mask(t, t_peak))
        y_class.append(1)
        y_peak.append(t_peak / T_total)

    for _ in range(num_per_class):
        curve = drw()
        a = np.random.uniform(amp_min, amp_max)
        fwhm = np.random.uniform(fwhm_min, fwhm_max)
        t_peak = np.random.uniform(peak_margin, T_total - peak_margin)
        if str(alpha_prior).lower() == "uniform":
            alpha = np.random.uniform(alpha_min, alpha_max)
        else:
            alpha = np.random.normal(alpha_mean, alpha_std)
        alpha = min(alpha, -1e-3)
        curve = inject_tde_flare(t, curve, a, t_peak, fwhm, alpha)
        x_all.append(curve.reshape(1, -1))
        masks.append(seasonal_mask(t, t_peak))
        y_class.append(2)
        y_peak.append(t_peak / T_total)

    return (
        np.asarray(x_all, dtype=np.float32),
        np.asarray(masks, dtype=np.float32),
        np.asarray(y_class, dtype=np.int64),
        np.asarray(y_peak, dtype=np.float32),
    )
