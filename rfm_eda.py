import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

rfm = pd.read_csv("data/processed/rfm_table.csv")

features = ["Recency", "Frequency", "Monetary"]

print("\nRFM Distribution Summary")
print(rfm[features].describe().round(2))

for feature in features:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=rfm, x=feature, bins=40, kde=True)
    plt.title(f"{feature} Distribution")
    plt.xlabel(feature)
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig(f"outputs/figures/{feature.lower()}_distribution.png")
    plt.show()

for feature in features:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=rfm[feature])
    plt.title(f"{feature} Boxplot")
    plt.xlabel(feature)
    plt.tight_layout()
    plt.savefig(f"outputs/figures/{feature.lower()}_boxplot.png")
    plt.show()