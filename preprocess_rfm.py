import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

rfm = pd.read_csv("data/processed/rfm_table.csv")

features = ["Recency", "Frequency", "Monetary"]

transformed = rfm[features].apply(lambda x: np.log1p(x))

scaler = StandardScaler()
scaled_features = scaler.fit_transform(transformed)

scaled_rfm = pd.DataFrame(
    scaled_features,
    columns=features
)

scaled_rfm.insert(0, "CustomerID", rfm["CustomerID"])

scaled_rfm.to_csv(
    "data/processed/scaled_rfm.csv",
    index=False
)

print("Preprocessing completed.")
print("Scaled dataset shape:", scaled_rfm.shape)
print("\nScaled feature summary:")
print(scaled_rfm[features].describe().round(3))