import pandas as pd
from sklearn.cluster import KMeans

rfm = pd.read_csv("data/processed/rfm_table.csv")
scaled_rfm = pd.read_csv("data/processed/scaled_rfm.csv")

features = ["Recency", "Frequency", "Monetary"]
X = scaled_rfm[features]

for k in [2, 3, 4]:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    results = rfm.copy()
    results["Cluster"] = labels

    print(f"\nResults for K={k}")
    print("\nCluster sizes:")
    print(results["Cluster"].value_counts().sort_index())

    print("\nCluster profiles:")
    profile = results.groupby("Cluster")[features].agg(
        ["mean", "median"]
    ).round(2)

    print(profile)