import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

scaled_rfm = pd.read_csv("data/processed/scaled_rfm.csv")

features = ["Recency", "Frequency", "Monetary"]
X = scaled_rfm[features]

inertia_values = []
silhouette_values = []
k_values = range(2, 11)

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    inertia_values.append(model.inertia_)
    silhouette_values.append(silhouette_score(X, labels))

    print(
        f"K={k} | "
        f"Inertia={model.inertia_:.2f} | "
        f"Silhouette={silhouette_values[-1]:.4f}"
    )

plt.figure(figsize=(8, 5))
plt.plot(k_values, inertia_values, marker="o")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.tight_layout()
plt.savefig("outputs/figures/elbow_method.png")
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(k_values, silhouette_values, marker="o")
plt.title("Silhouette Score for Different K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.tight_layout()
plt.savefig("outputs/figures/silhouette_scores.png")
plt.show()