"""Charts from the processed Parquet files -> data/reports/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from app.config import DATA_DIR


def main():
    files = sorted((DATA_DIR / "processed").glob("*.parquet"))
    if not files:
        raise SystemExit("No processed data yet. Run the ingestor first.")
    df = pd.concat(map(pd.read_parquet, files), ignore_index=True)
    local = df["ts"].dt.tz_convert("Asia/Karachi")
    out = DATA_DIR / "reports"
    out.mkdir(parents=True, exist_ok=True)

    charts = {
        "monthly_power": (df.groupby([local.dt.month, "city"])["power_kw"].mean().unstack(), "line", "Month"),
        "daily_profile": (df.groupby([local.dt.hour, "city"])["power_kw"].mean().unstack(), "line", "Hour (PKT)"),
        "city_ranking": (df.groupby("city")["power_kw"].mean().sort_values(), "barh", ""),
    }
    for name, (data, kind, label) in charts.items():
        ax = data.plot(kind=kind, figsize=(10, 6), title=name.replace("_", " ").title())
        if kind == "line":
            ax.set(xlabel=label, ylabel="Average power (kW)")
        else:
            ax.set(xlabel="Average power (kW)", ylabel="")
        plt.tight_layout()
        plt.savefig(out / f"{name}.png", dpi=150)
        plt.close()
    df.describe().to_csv(out / "summary.csv")
    print(f"Saved charts to {out}")


if __name__ == "__main__":
    main()
