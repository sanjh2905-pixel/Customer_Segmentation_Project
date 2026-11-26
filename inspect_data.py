import pandas as pd

file_path = "data/raw/Online Retail.xlsx"
df = pd.read_excel(file_path)

print("\n=DATASET OVERVIEW =")
print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\n=FIRST 5 ROWS =")
print(df.head())

print("\n= DATA TYPES =")
print(df.dtypes)

print("\n= MISSING VALUES =")
print(df.isnull().sum())

print("\n=DUPLICATE ROWS =")
print("Total duplicates:", df.duplicated().sum())

print("\n= UNIQUE CUSTOMERS =")
print("Unique Customer IDs:", df["CustomerID"].nunique())

print("\n= UNIQUE INVOICES =")
print("Unique Invoice Numbers:", df["InvoiceNo"].nunique())

print("\n= TRANSACTION DATE RANGE =")
print("Earliest date:", df["InvoiceDate"].min())
print("Latest date:", df["InvoiceDate"].max())

print("\n= CANCELLED INVOICES =")
cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
print("Cancelled transaction rows:", cancelled.sum())

print("\n= QUANTITY ANALYSIS =")
print("Negative quantities:", (df["Quantity"] < 0).sum())
print("Zero quantities:", (df["Quantity"] == 0).sum())

print("\n= UNIT PRICE ANALYSIS =")
print("Negative unit prices:", (df["UnitPrice"] < 0).sum())
print("Zero unit prices:", (df["UnitPrice"] == 0).sum())

print("\n=COUNTRY DISTRIBUTION =")
print(df["Country"].value_counts().head(10))

print("\n= NUMERICAL SUMMARY =")
print(df.describe())