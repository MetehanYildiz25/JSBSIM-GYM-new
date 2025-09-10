# tools/visualize_goals_pro.py
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

CENTER_LAT_DEG = 0.0
CENTER_LON_DEG = 0.0

def visualize():
    # ---- CSV dosya yolunu buraya sabit yaz ----
    csv_path = r"C:\Users\Administrator\Desktop\JSBSİ-gym\jsbsim-gym\telemetry\goals\run_20250826_093711.csv"

    required = ["episode", "goal_lat_deg", "goal_lon_deg", "goal_alt_m"]
    df = pd.read_csv(csv_path)
    if not all(c in df.columns for c in required):
        raise ValueError(f"CSV must contain columns: {required}")

    # Eğer CSV'de merkez kolonları varsa onları kullan
    center_lat = CENTER_LAT_DEG
    center_lon = CENTER_LON_DEG
    if {"center_lat_deg", "center_lon_deg"}.issubset(df.columns):
        # İlk satırdaki merkezi al (tüm episode’larda sabitse fark etmez)
        center_lat = float(df.loc[df.index[0], "center_lat_deg"])
        center_lon = float(df.loc[df.index[0], "center_lon_deg"])

    df = df.sort_values("episode").reset_index(drop=True)
    episodes = df["episode"].to_numpy()
    lats = df["goal_lat_deg"].to_numpy()
    lons = df["goal_lon_deg"].to_numpy()
    alts = df["goal_alt_m"].to_numpy()

    out_dir = os.path.join(os.path.dirname(csv_path), "..", "plots")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(csv_path))[0]

    # --------- 1) 2D Scatter (Lat-Lon) + MERKEZ ---------
    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(lons, lats, c=episodes, s=40, cmap="viridis",
                    edgecolor="k", linewidths=0.5, alpha=0.9, zorder=2)
    ax.plot(lons, lats, lw=1, alpha=0.35, color="gray", zorder=1)

    # Her 10. episode’u etiketle (istersen kapat: range koşulunu sil)
    for i, ep in enumerate(episodes):
        if int(ep) % 10 == 0:
            ax.annotate(str(int(ep)), (lons[i], lats[i]),
                        textcoords="offset points", xytext=(5, 4),
                        fontsize=8, color="black")

    # Son hedefi vurgula
    ax.scatter([lons[-1]], [lats[-1]], s=140, facecolor="none",
               edgecolor="red", linewidth=2, label="Last episode", zorder=3)

    # ---- SABİT MERKEZİ EKLE (ajan başlangıcı) ----
    ax.scatter([center_lon], [center_lat], s=220, marker="*",
               color="#ffb000", edgecolor="k", linewidth=1.2,
               label="Agent start (center)", zorder=4)
    ax.annotate("center", (center_lon, center_lat),
                textcoords="offset points", xytext=(8, 6),
                fontsize=9, color="black")

    ax.legend(loc="best")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Episode #", rotation=270, labelpad=12)

    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Goal Positions by Episode (with Agent Center)")
    ax.grid(True)
    ax.set_aspect("equal", adjustable="box")

    out_png_2d = os.path.join(out_dir, f"{base}_2d.png")
    fig.tight_layout()
    fig.savefig(out_png_2d, dpi=200)

    # --------- 2) 2D Hexbin Yoğunluk ---------
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    hb = ax2.hexbin(lons, lats, gridsize=50, mincnt=1, bins="log", cmap="magma")
    ax2.scatter([center_lon], [center_lat], s=160, marker="*",
                color="#ffb000", edgecolor="k", linewidth=1.2, zorder=3)
    ax2.set_xlabel("Longitude (deg)")
    ax2.set_ylabel("Latitude (deg)")
    ax2.set_title("Goal Density (Hexbin, log) + Center")
    cb2 = fig2.colorbar(hb, ax=ax2)
    cb2.set_label("log10(count)")
    ax2.grid(True)
    ax2.set_aspect("equal", adjustable="box")
    out_png_hex = os.path.join(out_dir, f"{base}_hex.png")
    fig2.tight_layout()
    fig2.savefig(out_png_hex, dpi=200)

    # --------- 3) 3D Scatter + MERKEZ ---------
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig3 = plt.figure(figsize=(10, 7))
    ax3 = fig3.add_subplot(111, projection="3d")

    p = ax3.scatter(lons, lats, alts, c=episodes, s=25, cmap="viridis", depthshade=True)
    ax3.plot(lons, lats, alts, color="gray", alpha=0.5, lw=1)

    # Merkez için bir referans yükseklik seç (median)
    center_alt = float(np.median(alts)) if len(alts) else 0.0
    ax3.scatter([center_lon], [center_lat], [center_alt], s=120, marker="*",
                color="#ffb000", edgecolor="k", linewidth=1.0, zorder=5)
    ax3.text(center_lon, center_lat, center_alt, " center", fontsize=9)

    ax3.set_xlabel("Longitude (deg)")
    ax3.set_ylabel("Latitude (deg)")
    ax3.set_zlabel("Altitude (m)")
    ax3.set_title("3D Goal Distribution by Episode (with Center)")
    cb3 = fig3.colorbar(p, ax=ax3, pad=0.1)
    cb3.set_label("Episode #")

    out_png_3d = os.path.join(out_dir, f"{base}_3d.png")
    fig3.tight_layout()
    fig3.savefig(out_png_3d, dpi=200)
    # --- etkileşimli pencere ---
    print("Interaktif 3D pencere açılıyor: sol tuş döndür, sağ tuş pan, tekerlek zoom.")
    plt.show()   # <-- burada pencere açılır ve fareyle döndürebilirsin
    print("Saved:")
    print(" -", out_png_2d)
    print(" -", out_png_hex)
    print(" -", out_png_3d)

if __name__ == "__main__":
    visualize()
