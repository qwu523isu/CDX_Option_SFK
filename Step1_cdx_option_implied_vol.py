import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq
import os
from mpl_toolkits.mplot3d import Axes3D

# Define base path
base_path = r"G:\My Drive\1_Career\Working Note\Related_Codes\3_Sticky_vol_by_strike_model"
output_dir = os.path.join(base_path, "Output", "Step1_implied_vol")
os.makedirs(output_dir, exist_ok=True)

# ---------------------------
# Implied vol solver (Bachelier)
# ---------------------------
def implied_vol_bachelier(C_mkt, S, K, T, option_type="call"):
    def price_diff(sigma):
        if sigma <= 0: 
            return C_mkt
        d = (S - K) / (sigma * np.sqrt(T))
        call = (S - K) * norm.cdf(d) + sigma * np.sqrt(T) * norm.pdf(d)
        if option_type == "call":
            return call - C_mkt
        elif option_type == "put":
            put = call - (S - K)  # parity
            return put - C_mkt
    
    # check maximum possible value at high sigma
    f_low = price_diff(1e-8)
    f_high = price_diff(5.0)

    if f_low * f_high > 0:
        return np.nan   # no solution in the range
        
    return brentq(price_diff, 1e-8, 5.0)

# ---------------------------
# Example strikes/maturities
# ---------------------------
strikes = np.array([0.0040, 0.0060, 0.0080])   # 40bp, 60bp, 80bp
maturities = np.array([0.25, 0.5, 1.0])        # 3m, 6m, 1y

# Synthetic call + put market premiums
option_prices_call = np.array([
    [0.00035, 0.00048, 0.00070],
    [0.00045, 0.00066, 0.00095],
    [0.00062, 0.00092, 0.00125]
])
option_prices_put = np.array([
    [0.00032, 0.00047, 0.00069],
    [0.00042, 0.00065, 0.00094],
    [0.00060, 0.00090, 0.00124]
])

# Compute IVs
iv_grid_call = np.zeros_like(option_prices_call)
iv_grid_put  = np.zeros_like(option_prices_put)

for i, T in enumerate(maturities):
    for j, K in enumerate(strikes):
        iv_grid_call[i, j] = implied_vol_bachelier(option_prices_call[i, j], S=0.0060, K=K, T=T, option_type="call")
        iv_grid_put[i, j]  = implied_vol_bachelier(option_prices_put[i, j],  S=0.0060, K=K, T=T, option_type="put")

# ---------------------------
# Plot and Save Results
# ---------------------------
K_grid, T_grid = np.meshgrid(strikes, maturities)

# ---------------------------
# Call IV Surface
# ---------------------------
fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(K_grid*1e4, T_grid, iv_grid_call, cmap="Blues", edgecolor="none")
ax.set_title("Call IV Surface")
ax.set_xlabel("Strike (bp)")
ax.set_ylabel("Maturity (y)")
ax.set_zlabel("Implied Vol")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "call_iv_surface.png"))
plt.close()

# ---------------------------
# Put IV Surface
# ---------------------------
fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(K_grid*1e4, T_grid, iv_grid_put, cmap="Reds", edgecolor="none")
ax.set_title("Put IV Surface")
ax.set_xlabel("Strike (bp)")
ax.set_ylabel("Maturity (y)")
ax.set_zlabel("Implied Vol")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "put_iv_surface.png"))
plt.close()

# ---------------------------
# Difference Surface (Arbitrage Check)
# ---------------------------
iv_diff = iv_grid_call - iv_grid_put

fig = plt.figure(figsize=(7,5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(K_grid*1e4, T_grid, iv_diff, cmap="coolwarm", edgecolor="none")
ax.set_title("IV Difference (Call - Put)")
ax.set_xlabel("Strike (bp)")
ax.set_ylabel("Maturity (y)")
ax.set_zlabel("Δ IV")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "iv_difference_surface.png"))
plt.close()

print(f"Plots saved in: {output_dir}")

# Save IV grids into CSVs
pd.DataFrame(iv_grid_call, index=maturities, columns=strikes).to_csv(
    os.path.join(output_dir, "iv_grid_call.csv")
)
pd.DataFrame(iv_grid_put, index=maturities, columns=strikes).to_csv(
    os.path.join(output_dir, "iv_grid_put.csv")
)
pd.DataFrame(iv_diff, index=maturities, columns=strikes).to_csv(
    os.path.join(output_dir, "iv_diff.csv")
)


