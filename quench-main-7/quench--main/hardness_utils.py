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
