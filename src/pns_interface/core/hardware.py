"""Hardware limits for the MRI gradient system."""

import math
from functools import lru_cache

MAX_GRADIENT_MT_PER_M = 200.0
MAX_SLEW_T_PER_M_PER_S = 900.0
MAX_SLEW_RATE_MT_PER_M_PER_MS = MAX_SLEW_T_PER_M_PER_S

def max_gradient_for_tau(tau_us, axis=None):
    """Return the maximum achievable gradient (mT/m) for a given rise time
    tau_us along `axis`.

    The gradient value used throughout the project is the magnitude of the
    gradient vector; each physical channel c plays G * w_c, with
    w_c = |a_c| / ||a||.  The hardware limits (MAX_GRADIENT_MT_PER_M and
    MAX_SLEW_T_PER_M_PER_S) apply to EACH channel individually, so the
    largest deliverable magnitude is the single-channel limit divided by
    max_c(w_c): 200 mT/m on [1,0,0], 282.8 on [1,1,0], 346.4 on [1,1,1]
    (at saturation).  With no (or a null) axis, the single-channel limit
    is returned unchanged.
    """
    tau_ms = tau_us / 1000.0
    gradient_from_slew = MAX_SLEW_RATE_MT_PER_M_PER_MS * tau_ms
    channel_limit = min(gradient_from_slew, MAX_GRADIENT_MT_PER_M)
    if axis is None:
        return channel_limit
    if isinstance(axis, str):
        axis = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(axis.strip().lower())
        if axis is None:
            return channel_limit
    w_max = max(_axis_weights(axis))
    if w_max <= 0:
        return channel_limit
    return channel_limit / w_max


# Fixed plateau duration (us) used in the trapezoid.
PLATEAU_DURATION_US = 500
# Number of lobes in the trapezoid.
N_LOBES = 64

# Forbidden frequency bands with the maximum allowed amplitude (mT/m) of
# the gradient *spectral component* falling in the band, per physical
# axis.  Each entry: (f_low_hz, f_high_hz, (max_X, max_Y, max_Z)).
# This applies to the fundamental AND to every harmonic of the waveform.
FORBIDDEN_BANDS = [
    (555, 625, (20, 20, 90)),
    (1030, 1100, (20, 20, 90)),
    (1200, 1250, (90, 40, 90)),
    (1280, 1330, (30, 20, 90)),
    (1375, 1455, (10, 10, 30)),
    (1655, 1725, (20, 20, 90)),
    (1730, 1800, (90, 90, 30)),
    (1800, 1990, (20, 10, 10)),
    (2080, 2205, (20, 20, 30)),
    (2390, 2490, (20, 20, 90)),
]

# Extra safety margin (Hz) added on both sides of every band when testing
# harmonics (the finite 128-lobe train has spectral lines ~1.5 % wide).
BAND_MARGIN_HZ = 10.0

# Legacy (centre, half-width) view of the bands, still used for tau
# validity (fundamental only) and for UI messages.
FORBIDDEN_FREQUENCIES_HZ = [((lo + hi) / 2, (hi - lo) / 2) for lo, hi, _ in FORBIDDEN_BANDS]

def tau_to_frequency(tau_us, plateau_us=PLATEAU_DURATION_US):
    """Fundamental frequency (Hz) of a trapezoid cycle with the given
    rise time and fixed plateau duration."""
    period_s = (4 * tau_us + 2*plateau_us) * 1e-6
    if period_s <= 0:
        return float("inf")
    return 1.0 / period_s


def frequency_to_tau(frequency_hz, plateau_us=PLATEAU_DURATION_US):
    """Inverse of tau_to_frequency: rise time (us) that produces this
    frequency, given the fixed plateau duration."""
    if frequency_hz <= 0:
        return float("inf")
    period_us = 1.0 / frequency_hz * 1e6
    return (period_us  - 2*plateau_us)/ 4


def forbidden_tau_ranges_us(plateau_us=PLATEAU_DURATION_US):
    """Convert FORBIDDEN_FREQUENCIES_HZ into a list of (tau_min, tau_max)
    ranges (us) to exclude.

    Frequency decreases as tau increases, so the *high* edge of a
    frequency band maps to the *low* edge of the corresponding tau
    band, and vice versa.
    """
    ranges = []
    for freq_hz, tol_hz in FORBIDDEN_FREQUENCIES_HZ:
        f_high = freq_hz + tol_hz
        f_low = freq_hz - tol_hz

        tau_min = max(0.0, frequency_to_tau(f_high, plateau_us))
        tau_max = frequency_to_tau(f_low, plateau_us) if f_low > 0 else float("inf")

        if tau_max < tau_min:
            tau_min, tau_max = tau_max, tau_min

        ranges.append((tau_min, tau_max))
    return ranges


def is_tau_forbidden(tau_us, plateau_us=PLATEAU_DURATION_US):
    """True if this rise time falls inside an excluded resonance band."""
    return any(lo <= tau_us <= hi for lo, hi in forbidden_tau_ranges_us(plateau_us))


def forbidden_tau_ranges_with_frequencies(plateau_us=PLATEAU_DURATION_US):
    """Same as forbidden_tau_ranges_us, but paired with the originating
    (frequency_hz, tolerance_hz) entry -- useful for labeling excluded
    zones in the UI."""
    return list(zip(FORBIDDEN_FREQUENCIES_HZ, forbidden_tau_ranges_us(plateau_us)))


# ----------------------------------------------------------------------
# Harmonic content of the bipolar trapezoid train vs. forbidden bands
# ----------------------------------------------------------------------
#
# The test waveform is a bipolar trapezoid train: +G plateau, ramp through
# zero to -G (over 2*tau), -G plateau, ramp back.  Period T = 4*tau + 2*P.
# It is half-wave antisymmetric, so it only contains ODD harmonics
# n*f0 (f0 = 1/T), g(t) = sum_n b_n * sin(2*pi*n*f0*t), with b_n expressed
# in units of the plateau amplitude G.  The amplitude of the n-th spectral
# component is therefore  b_n * G  (mT/m).

def harmonic_amplitude(n, tau_us, plateau_us=PLATEAU_DURATION_US):
    """Amplitude b_n of the n-th harmonic, relative to the plateau gradient G
    (exact closed form; n must be odd, tau_us > 0)."""
    tau = tau_us * 1e-6
    plateau = plateau_us * 1e-6
    period = 4 * tau + 2 * plateau
    w = 2 * math.pi * n / period

    def s(a, b):
        return (math.sin(w * b) - math.sin(w * a)) / w

    total = s(0, tau) - s(tau + plateau, 3 * tau + plateau) + s(3 * tau + 2 * plateau, period)
    return abs(total / (n * math.pi * tau))


def _axis_weights(axis):
    """Per-channel weights of the gradient direction (unit vector). With no
    (or a null) axis, assume the worst case: full amplitude on every channel."""
    if axis is None:
        return (1.0, 1.0, 1.0)
    comps = [float(c) for c in axis]
    magnitude = math.sqrt(sum(c * c for c in comps))
    if magnitude == 0:
        return (1.0, 1.0, 1.0)
    return tuple(abs(c) / magnitude for c in comps)


def harmonic_limit_for_tau(tau_us, axis=None, plateau_us=PLATEAU_DURATION_US, max_order=None):
    """Largest plateau gradient (mT/m) such that every harmonic of the
    waveform stays below the allowed amplitude of the forbidden band it
    falls in, on every active channel.

    Returns (limit_mT_per_m, band_index, harmonic_order) of the most
    restrictive constraint, or (inf, None, None) if no harmonic hits a band.

    max_order : only consider harmonics up to this order (max_order=1
                keeps the fundamental alone; None = every harmonic).
    """
    f0 = tau_to_frequency(tau_us, plateau_us)
    weights = _axis_weights(axis)
    f_top = max(hi for _, hi, _ in FORBIDDEN_BANDS) + BAND_MARGIN_HZ

    best = (float("inf"), None, None)
    n = 1
    while n * f0 <= f_top and (max_order is None or n <= max_order):
        f = n * f0
        for idx, (lo, hi, limits) in enumerate(FORBIDDEN_BANDS):
            if lo - BAND_MARGIN_HZ <= f <= hi + BAND_MARGIN_HZ:
                b = harmonic_amplitude(n, tau_us, plateau_us)
                if b < 1e-9:
                    continue
                for channel, weight in enumerate(weights):
                    if weight <= 0:
                        continue
                    cap = limits[channel] / (weight * b)
                    if cap < best[0]:
                        best = (cap, idx, n)
        n += 2
    return best


@lru_cache(maxsize=64)
def _harmonic_zones_cached(x_max_us, axis_key, plateau_us, step_us):
    zones = []
    current = None
    tau = step_us
    while tau <= x_max_us:
        limit, band_idx, n = harmonic_limit_for_tau(tau, axis_key, plateau_us)
        if limit < max_gradient_for_tau(tau, axis_key):
            if current and current["band_idx"] == band_idx and current["n"] == n:
                current["points"].append((tau, limit))
            else:
                lo, hi, _ = FORBIDDEN_BANDS[band_idx]
                current = {"band_idx": band_idx, "n": n,
                           "f_lo": lo, "f_hi": hi, "points": [(tau, limit)]}
                zones.append(current)
        else:
            current = None
        tau += step_us
    return tuple(
        {**z, "points": tuple(z["points"]),
         "tau_lo": z["points"][0][0], "tau_hi": z["points"][-1][0]}
        for z in zones
    )


def harmonic_forbidden_zones(x_max_us, axis=None, plateau_us=PLATEAU_DURATION_US, step_us=1):
    """Regions of the (tau, G) plane where some harmonic exceeds the allowed
    amplitude of a forbidden band, i.e. G > harmonic_limit_for_tau(tau, axis)
    (only where this limit is stricter than the hardware/slew limit).

    Returns a list of dicts: band_idx, n (limiting harmonic order),
    f_lo/f_hi (band, Hz), tau_lo/tau_hi (us) and points = [(tau, G_limit), ...]
    (the lower edge of the zone; the zone extends upward from it).
    """
    axis_key = None if axis is None else tuple(float(c) for c in axis)
    return list(_harmonic_zones_cached(int(x_max_us), axis_key, plateau_us, step_us))


# ----------------------------------------------------------------------
# Forbidden rise times (fundamental OR harmonics), independent of the
# gradient actually used
# ----------------------------------------------------------------------
#
# A rise time is forbidden when the fundamental falls in a forbidden band,
# or when a harmonic falls in a band and, at the *maximum* gradient
# deliverable at that rise time, its amplitude exceeds the amplitude allowed
# for that band. Whether a lower gradient would be acceptable is deliberately
# ignored: the whole rise time is excluded.

def forbidden_band_for_tau(tau_us, axis=None, plateau_us=PLATEAU_DURATION_US, block_harmonics=True):
    """Why this rise time is forbidden, or None if it is allowed.

    Returns {"band": (f_lo_hz, f_hi_hz), "n": harmonic_order} where n == 1
    means the fundamental itself is in the band.

    block_harmonics=False keeps only the restriction on the fundamental:
    a rise time is then forbidden only because of n == 1.
    """
    if tau_us <= 0:
        return None
    for (freq_hz, tol_hz), (lo, hi) in zip(
        FORBIDDEN_FREQUENCIES_HZ, forbidden_tau_ranges_us(plateau_us)
    ):
        if lo <= tau_us <= hi:
            return {"band": (freq_hz - tol_hz, freq_hz + tol_hz), "n": 1}
    limit, band_idx, n = harmonic_limit_for_tau(
        tau_us, axis, plateau_us, max_order=None if block_harmonics else 1)
    if band_idx is not None and limit < max_gradient_for_tau(tau_us, axis):
        lo, hi, _ = FORBIDDEN_BANDS[band_idx]
        return {"band": (lo, hi), "n": n}
    return None


@lru_cache(maxsize=64)
def _forbidden_tau_zones_cached(x_max_us, axis_key, plateau_us, block_harmonics):
    zones, current = [], None
    for tau in range(1, x_max_us + 1):
        info = forbidden_band_for_tau(tau, axis_key, plateau_us, block_harmonics)
        if info is None:
            current = None
            continue
        if current and current["band"] == info["band"] and current["n"] == info["n"]:
            current["tau_hi"] = tau
        else:
            current = {"band": info["band"], "n": info["n"], "tau_lo": tau, "tau_hi": tau}
            zones.append(current)
    return tuple(
        {**z, "f_lo": z["band"][0], "f_hi": z["band"][1]} for z in zones
    )


def forbidden_tau_zones(x_max_us, axis=None, plateau_us=PLATEAU_DURATION_US, block_harmonics=True):
    """Contiguous forbidden rise-time ranges (1 us resolution) up to x_max_us
    for this gradient axis: dicts with tau_lo, tau_hi (us), f_lo, f_hi (Hz,
    the forbidden band) and n (1 = fundamental, else the harmonic order).
    With block_harmonics=False only the fundamental restriction remains."""
    axis_key = None if axis is None else tuple(float(c) for c in axis)
    return list(_forbidden_tau_zones_cached(int(x_max_us), axis_key, plateau_us, bool(block_harmonics)))
