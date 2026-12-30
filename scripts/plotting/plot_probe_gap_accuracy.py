# plot_probe_gap_accuracy.py
import os
import pandas as pd
import matplotlib.pyplot as plt

FILES = {
    "Baseline": "results/metrics.csv",
    "Proposed (lambda=0.05)": "results/metrics_adaptive_retention.csv",
    "Ablation (lambda=0.5)": "results/metrics_adaptive_retention_lam0p5.csv",
}
# Adjust these column names if your CSV has a header row with different names --
# this assumes the no-header layout seen in our grep output: split,metric,bucket,value,n
COLS = ["split", "metric", "bucket", "value", "n"]


def main():
    os.makedirs("plots", exist_ok=True)
    plt.figure(figsize=(7, 5))
    for label, path in FILES.items():
        df = pd.read_csv(path, header=None, names=COLS)
        sub = df[(df["split"] == "stress_gap_512") & (df["metric"] == "accuracy_by_probe_gap")]
        sub = sub.copy()
        sub["bucket"] = sub["bucket"].astype(float)
        sub["value"] = sub["value"].astype(float)
        sub = sub.sort_values("bucket")
        plt.plot(sub["bucket"], sub["value"], marker="o", markersize=3, label=label)

    plt.axhline(0.25, color="gray", linestyle="--", linewidth=1, label="chance (~0.25)")
    plt.xlabel("SET-to-QUERY delay (probe_gap)")
    plt.ylabel("accuracy")
    plt.title("Accuracy vs. SET-to-QUERY delay, stress_gap_512")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/probe_gap_accuracy.png", dpi=200)
    print("saved plots/probe_gap_accuracy.png")


if __name__ == "__main__":
    main()