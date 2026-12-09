import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/retail_sales.csv")

sales = df.groupby("Product Category")["Total Amount"].sum()

plt.figure(figsize=(8, 5))
plt.bar(sales.index, sales.values)
plt.xlabel("Product Category")
plt.ylabel("Total Amount")
plt.title("Total Amount by Product Category")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("total_amount_barchart.png")
print("Chart saved!")