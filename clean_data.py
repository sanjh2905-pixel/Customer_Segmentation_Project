import pandas as pd

df = pd.read_excel("data/raw/Online Retail.xlsx")

original_rows = len(df)

df = df.drop_duplicates().copy()

df = df.dropna(subset=["CustomerID"]).copy()

df = df[~df["InvoiceNo"].astype(str).str.startswith("C")].copy()

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)].copy()

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

df.to_csv("data/processed/cleaned_retail.csv", index=False)

print("\nData Cleaning Summary")
print("Original rows:", original_rows)
print("Rows after cleaning:", len(df))
print("Rows removed:", original_rows - len(df))
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicates:", df.duplicated().sum())
print("Unique customers:", df["CustomerID"].nunique())
print("Unique invoices:", df["InvoiceNo"].nunique())
print("Total sales value:", round(df["TotalAmount"].sum(), 2))

print("\nCleaned Dataset Preview")
print(df.head())

print("\nCleaned Dataset Shape")
print(df.shape)