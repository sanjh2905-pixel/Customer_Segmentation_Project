import pandas as pd

df = pd.read_csv("data/processed/cleaned_retail.csv")

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda dates: (reference_date - dates.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalAmount", "sum")
)

rfm = rfm.reset_index()

rfm.to_csv("data/processed/rfm_table.csv", index=False)

print("\nRFM Analysis")
print("Reference date:", reference_date)
print("Total customers:", len(rfm))

print("\nRFM Table Preview")
print(rfm.head())

print("\nRFM Statistics")
print(rfm[["Recency", "Frequency", "Monetary"]].describe().round(2))

print("\nRFM Table Shape")
print(rfm.shape)