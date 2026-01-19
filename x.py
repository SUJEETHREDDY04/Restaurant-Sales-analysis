import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)

df = pd.read_csv("restaurant_sales_data.csv")

print("Dataset Shape:", df.shape)
print(df.info())
print(df.head())

df["date"] = pd.to_datetime(df["date"])

numeric_cols = ["total_bill", "tip", "party_size"]

for col in numeric_cols:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()

for col in numeric_cols:
    plt.figure()
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.show()

for col in numeric_cols:
    plt.figure()
    sns.violinplot(x=df[col])
    plt.title(f"Violin Plot of {col}")
    plt.xlabel(col)
    plt.show()

plt.figure()
sns.scatterplot(x="total_bill", y="tip", data=df)
plt.title("Total Bill vs Tip")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()

plt.figure()
sns.regplot(x="total_bill", y="tip", data=df)
plt.title("Regression: Total Bill vs Tip")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()

plt.figure()
sns.scatterplot(
    x="total_bill",
    y="tip",
    hue="customer_gender",
    style="time",
    size="party_size",
    data=df
)
plt.title("Bill vs Tip (Gender, Time & Party Size)")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.show()

plt.figure()
sns.boxplot(x="day", y="total_bill", data=df)
plt.title("Total Bill by Day")
plt.xlabel("Day")
plt.ylabel("Total Bill")
plt.show()

plt.figure()
sns.violinplot(x="time", y="total_bill", data=df)
plt.title("Total Bill Distribution by Time")
plt.xlabel("Time")
plt.ylabel("Total Bill")
plt.show()

plt.figure()
sns.barplot(x="day", y="tip", data=df)
plt.title("Average Tip by Day")
plt.xlabel("Day")
plt.ylabel("Average Tip")
plt.show()

corr = df[numeric_cols].corr()

plt.figure()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()