from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(__file__).parent

# 1. Create practice data (made up, NOT real customers)
rng = np.random.default_rng(42)
n = 300
age = rng.integers(18, 61, n)
orders = rng.integers(1, 16, n)
order_value = rng.normal(1500, 400, n) + np.where((age >= 26) & (age <= 40), 700, 0)
df = pd.DataFrame({
    "customer_id": np.arange(1, n + 1),
    "age": age,
    "city": rng.choice(["Mumbai", "Pune", "Thane", "Nashik"], n, p=[0.4, 0.25, 0.2, 0.15]),
    "orders": orders,
    "total_spend": (orders * order_value.clip(300)).round(),
})
df.to_csv(folder / "customers.csv", index=False)

# 2. Segment by age
df["age_group"] = pd.cut(df["age"], [17, 25, 40, 60], labels=["18-25", "26-40", "41-60"])

# 3. Segment by buying pattern (number of orders)
df["buyer_type"] = pd.cut(df["orders"], [0, 4, 10, 15],
                          labels=["Occasional", "Regular", "Frequent"])

# 4. Find the most valuable groups
for col in ["age_group", "city", "buyer_type"]:
    t = df.groupby(col, observed=True)["total_spend"].agg(["count", "sum", "mean"])
    t["share_%"] = t["sum"] / t["sum"].sum() * 100
    print("\n", t.round(1))

top = df.nlargest(int(n * 0.2), "total_spend")
print("\nTop 20% customers' share of sales:",
      round(top["total_spend"].sum() / df["total_spend"].sum() * 100, 1))

# 5. Visual report
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for a, col, title in [(ax[0, 0], "age_group", "Sales by age group"),
                      (ax[0, 1], "city", "Sales by city"),
                      (ax[1, 0], "buyer_type", "Sales by buyer type")]:
    df.groupby(col, observed=True)["total_spend"].sum().plot(kind="bar", ax=a, rot=0, color="teal")
    a.set(title=title, xlabel="", ylabel="Total spend (Rs)")
    a.ticklabel_format(axis="y", style="plain")
ax[1, 1].scatter(df["age"], df["total_spend"], alpha=0.5, color="purple")
ax[1, 1].set(title="Age vs spend", xlabel="Age", ylabel="Total spend (Rs)")
fig.suptitle("Customer Insights (practice data)", fontsize=16)
plt.tight_layout()
plt.savefig(folder / "customer_report.png", dpi=120)
print("\nSaved customer_report.png")