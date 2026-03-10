import pandas as pd

try:
    df_india = pd.read_excel(r"c:\Users\vkmsd\OneDrive\Desktop\IrisPicAnaemia\dataset anemia\India\India.xlsx")
    print("India Dataset:")
    print(df_india.head())
    print("\nColumns:", df_india.columns.tolist())
except Exception as e:
    print("Error reading India:", e)

try:
    df_italy = pd.read_excel(r"c:\Users\vkmsd\OneDrive\Desktop\IrisPicAnaemia\dataset anemia\Italy\Italy.xlsx")
    print("\nItaly Dataset:")
    print(df_italy.head())
    print("\nColumns:", df_italy.columns.tolist())
except Exception as e:
    print("Error reading Italy:", e)
