import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

rfm = pd.read_csv("data/processed/rfm_table.csv")
scaled_rfm = pd.read_csv("data/processed/scaled_rfm.csv")

features = ["Recency", "Frequency", "Monetary"]
X = scaled_rfm[features]

model = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = model.fit_predict(X)

rfm.to_csv(
    "data/processed/customer_segments.csv",
    index=False
)

profile = rfm.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Recency_Mean=("Recency", "mean"),
    Recency_Median=("Recency", "median"),
    Frequency_Mean=("Frequency", "mean"),
    Frequency_Median=("Frequency", "median"),
    Monetary_Mean=("Monetary", "mean"),
    Monetary_Median=("Monetary", "median")
).round(2)

profile["Customer_Percentage"] = (
    profile["Customer_Count"] / len(rfm) * 100
).round(2)

profile.to_csv("outputs/reports/cluster_profiles.csv")

print("Final segmentation completed.")
print("\nCluster Profiles:")
print(profile)

plt.figure(figsize=(8, 5))
profile["Customer_Count"].plot(kind="bar")
plt.title("Customer Distribution Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/cluster_distribution.png")
plt.show()