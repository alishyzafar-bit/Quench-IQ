"""Shared hardness helpers (single source of truth)."""
import numpy as np

# ASTM E140 (non-austenitic steel) approximate HRC <-> HV table
_HRC = np.array([20, 25, 30, 35, 40, 45, 50, 55, 58, 60, 62, 65, 67], dtype=float)
_HV = np.array([238, 266, 302, 345, 392, 446, 513, 595, 653, 697, 746, 832, 900], dtype=float)

def hv_to_hrc(hv):
    """Convert Vickers to Rockwell C using the ASTM E140 table (clamped 20-67 HRC)."""
    return float(np.interp(hv, _HV, _HRC))

def hrc_to_hv(hrc):
    """Convert Rockwell C to Vickers using the ASTM E140 table (clamped 238-900 HV)."""
    return float(np.interp(hrc, _HRC, _HV))

def max_martensite_hrc(carbon):
    """Approximate as-quenched hardness of 100% martensite vs carbon (wt%)."""
    return float(np.clip(19.0 + 60.0 * np.sqrt(max(carbon, 0.0)), 20.0, 65.0))


# --- Grossmann ideal critical diameter (ASTM A255 multiplicative factors) ---
# Base diameter curve, inches at ASTM grain size G = 7, peaking near 0.80 wt% C
_C_KNOTS = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10])
_DBASE_G7 = np.array([0.05, 0.09, 0.14, 0.18, 0.215, 0.245, 0.270, 0.290, 0.300, 0.285, 0.265, 0.245])


def grossmann_di_inch(comp, astm_G=7.0):
    """Ideal critical diameter DI (inches) from chemistry and ASTM grain size."""
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    D_base = float(np.interp(C, _C_KNOTS, _DBASE_G7)) * (1.0 - 0.05 * (astm_G - 7.0))
    D_base = max(D_base, 0.01)

    f_Mn = 1.0 + 3.333 * Mn if Mn <= 1.2 else 1.0 + 3.333 * 1.2 + 5.1 * (Mn - 1.2)
    f_Si = 1.0 + 0.70 * Si
    f_Cr = 1.0 + 2.16 * Cr
    f_Ni = 1.0 + 0.363 * Ni
    f_Mo = 1.0 + 3.00 * Mo

    return float(D_base * f_Mn * f_Si * f_Cr * f_Ni * f_Mo)


# Lowest Vickers value for which the table above defines a Rockwell C value.
HRC_TABLE_MIN_HV = float(_HV[0])


def below_hrc_range(hv):
    """True when hv lies below the tabulated Rockwell C range and any HRC is a bound."""
    return float(hv) < HRC_TABLE_MIN_HV


def hv_to_hrc_with_flag(hv):
    """Return (HRC, below_range). below_range marks outputs pinned at the 20 HRC bound."""
    return hv_to_hrc(hv), below_hrc_range(hv)
