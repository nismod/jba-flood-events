"""Effective return period behind a flood defence.

From the JBA Global Flood Model 2020 technical report, section 4.2.3 (p.35-37):

- An event whose RP is at or below the defence standard of protection (SoP)
  causes no flooding.
- Above the SoP, the RP of the overtopping water is read from a flow growth
  curve: a Generalised Logistic (GLO) distribution of annual maximum flow,
  scaled so that the median (2-year) flow has growth factor 1.

The growth factor at RP T is

    x(T) = 1 + (beta / k) * (1 - (T - 1) ** -k)

and the effective RP T' is the one whose growth above the median equals the
event's growth above the SoP:

    x(T') - 1 = x(T) - x(SoP)

which gives

    T' = 1 + (1 + (T - 1) ** -k - (SoP - 1) ** -k) ** (-1 / k)

`beta` cancels, so the curve has one shape parameter, `k`. The report doesn't
publish the fitted GLO parameters. The default k = -0.163 was fitted here to
the ten worked examples in the report's Table 3 (e.g. a 200-year flow behind
a 50-year defence acts as 12.5-year); it reproduces them to within about 2%.

The effective RP then sets the flood depth through the usual RP-to-depth
interpolation, so effective RPs below the cell's onset RP (e.g. the HORP of
11 years) give no flooding.
"""

import numpy as np

# GLO shape parameter fitted to Table 3 of the JBA technical report
GROWTH_CURVE_K = -0.163


def effective_rp(rp, sop, k: float = GROWTH_CURVE_K) -> np.ndarray:
    """Effective RP behind a defence, for arrays of event RP and SoP that broadcast.

    Returns 0 where rp <= sop (no flooding) and rp where there is no defence
    (sop NaN). SoPs below 2 years are treated as 2, the median flow, which
    leaves the RP unchanged.
    """
    rp = np.asarray(rp, dtype=float)
    sop = np.asarray(sop, dtype=float)
    defended = ~np.isnan(sop)
    s = np.maximum(np.where(defended, sop, 2.0), 2.0)
    t = np.maximum(rp, 2.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = 1 + (t - 1) ** -k - (s - 1) ** -k
        reduced = 1 + base ** (-1 / k)
    out = np.where(defended, reduced, rp)
    return np.where(defended & (rp <= sop), 0.0, out)
