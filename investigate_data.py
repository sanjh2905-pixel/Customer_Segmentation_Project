import pandas as pd

df = pd.read_excel("data/raw/Online Retail.xlsx")

cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
negative_quantity = df["Quantity"] < 0
negative_price = df["UnitPrice"] < 0
zero_price = df["UnitPrice"] == 0

print("\nCancellation and Return Analysis")
print("Cancelled invoice rows:", cancelled.sum())
print("Negative quantity rows:", negative_quantity.sum())
print("Both cancelled and negative quantity:", (cancelled & negative_quantity).sum())
print("Negative quantity without C invoice:", (~cancelled & negative_quantity).sum())

print("\nNegative Price Records")
print(df.loc[negative_price])

print("\nZero Price Records")
print(df.loc[zero_price].head(10))

print("\nCancelled Invoice Samples")
print(df.loc[cancelled].head(10))

print("\nNegative Quantity Samples")
print(df.loc[negative_quantity].head(10))

print("\nDuplicate Record Samples")
print(df.loc[df.duplicated()].head(10))

print("\nMissing CustomerID Records")
print(df.loc[df["CustomerID"].isna()].head(10))