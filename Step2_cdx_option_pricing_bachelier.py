import os
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import norm

# ============================
# Paths
# ============================
base_path = r"G:\My Drive\1_Career\Working Note\Related_Codes\3_Sticky_vol_by_strike_model"
output_dir = os.path.join(base_path, "Output", "Step1_implied_vol")

# ============================
# Load implied vol surfaces (from Step1)
# ============================
iv_grid_call = pd.read_csv(os.path.join(output_dir, "iv_grid_call.csv"), index_col=0)
iv_grid_put  = pd.read_csv(os.path.join(output_dir, "iv_grid_put.csv"), index_col=0)

# --- Clean NaNs by interpolation ---
iv_grid_call = iv_grid_call.interpolate(method="linear", axis=1).interpolate(method="linear", axis=0)
iv_grid_call = iv_grid_call.fillna(method="bfill").fillna(method="ffill")

iv_grid_put = iv_grid_put.interpolate(method="linear", axis=1).interpolate(method="linear", axis=0)
iv_grid_put = iv_grid_put.fillna(method="bfill").fillna(method="ffill")

maturities = iv_grid_call.index.astype(float).values
strikes = iv_grid_call.columns.astype(float).values

# Build interpolators
iv_interp_call = RegularGridInterpolator((maturities, strikes), iv_grid_call.values)
iv_interp_put  = RegularGridInterpolator((maturities, strikes), iv_grid_put.values)

def get_implied_vol(T, K, option_type="call"):
    if option_type == "call":
        return float(iv_interp_call([[T, K]]))
    elif option_type == "put":
        return float(iv_interp_put([[T, K]]))
    else:
        raise ValueError("option_type must be 'call' or 'put'")

# ============================
# Bachelier Pricing
# ============================
def bachelier_price(S, K, T, vol_quote, option_type="call", notional=1e7):
    sigma = vol_quote * K   # SFK scaling
    d = (S - K) / (sigma * np.sqrt(T))
    call = (S - K) * norm.cdf(d) + sigma * np.sqrt(T) * norm.pdf(d)

    if option_type == "call":
        price = call
        delta = norm.cdf(d)
    else:
        put = call - (S - K)
        price = put
        delta = norm.cdf(d) - 1

    return price * 1e4, price * notional, delta  # bp, USD, delta

# ============================
# Example Usage
# ============================
S0 = 0.0060  # spot spread

# Example options to price
examples = [
    (0.0060, 0.5, "call"),  # ATM 6m call
    (0.0060, 0.5, "put"),   # ATM 6m put
    (0.0070, 1.0, "call"),  # OTM 1y call
    (0.0050, 1.0, "put")    # OTM 1y put
]

for K, T, opt_type in examples:
    iv_used = get_implied_vol(T, K, option_type=opt_type)
    price_bp, premium_usd, delta = bachelier_price(S0, K, T, iv_used, option_type=opt_type)
    print(f"{opt_type.upper()} | K={K:.4f}, T={T}y | IV={iv_used:.2%} | Price={price_bp:.2f} bp | Premium=${premium_usd:,.0f} | Delta={delta:.2f}")
