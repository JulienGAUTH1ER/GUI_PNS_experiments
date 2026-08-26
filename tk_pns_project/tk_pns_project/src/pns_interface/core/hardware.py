"""Hardware limits for the MRI gradient system."""

MAX_GRADIENT_MT_PER_M = 200.0
MAX_SLEW_T_PER_M_PER_S = 900.0
MAX_SLEW_RATE_MT_PER_M_PER_MS = MAX_SLEW_T_PER_M_PER_S

def max_gradient_for_tau(tau_us):
    """Return the maximum achievable gradient for a given
    rise time tau_us."""

    tau_ms = tau_us / 1000.0
    gradient_from_slew = MAX_SLEW_RATE_MT_PER_M_PER_MS * tau_ms
    
    return min(gradient_from_slew,MAX_GRADIENT_MT_PER_M,)


# ----------------------------------------------------------------
# Mechanical resonance exclusion
# ----------------------------------------------------------------
# Each test pulse is a trapezoid with rise_time = flat_time = fall_time
# = tau_us (see pulseq_export.build_pns_test_sequence), repeated with a
# fixed delay between repeats. The mechanically-relevant fundamental
# frequency of one rise+plateau+fall+plateau cycle is:
#
#     f = 1 / (2 * (tau_us + PLATEAU_DURATION_US) * 1e-6)
#
# Edit PLATEAU_DURATION_US and FORBIDDEN_FREQUENCIES_HZ below to match
# your scanner's known resonances.

# Fixed plateau duration (us) used in the trapezoid.
PLATEAU_DURATION_US = 500
# Number of lobes in the trapezoid.
N_LOBES = 128

# Tolerance_hz is the half-width of the excluded band around that frequency
FORBIDDEN_FREQUENCIES_HZ = [
    (580, 70),
    (1045, 70),
    (1395, 70),
    (1675, 150), #This frequency does not appear in the Siemens provided list, we will take a 150 Hz tolerance to be safe. The Siemens list has a 100 Hz tolerance for this frequency, but we will take a 150 Hz tolerance to be safe.
    (1865, 150),
]


def tau_to_frequency(tau_us, plateau_us=PLATEAU_DURATION_US):
    """Fundamental frequency (Hz) of a trapezoid cycle with the given
    rise time and fixed plateau duration."""
    period_s = 2 * (tau_us + plateau_us) * 1e-6
    if period_s <= 0:
        return float("inf")
    return 1.0 / period_s


def frequency_to_tau(frequency_hz, plateau_us=PLATEAU_DURATION_US):
    """Inverse of tau_to_frequency: rise time (us) that produces this
    frequency, given the fixed plateau duration."""
    if frequency_hz <= 0:
        return float("inf")
    period_us = 1.0 / frequency_hz * 1e6
    return period_us / 2 - plateau_us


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