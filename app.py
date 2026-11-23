import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

# ====================================
# CREATE DATASET
# ====================================
def create_dataset():
    np.random.seed(42)

    products = [
        'Milk', 'Bread', 'Ice Cream', 'Soup', 'Juice', 'Chocolates',
        'Rice', 'Biscuits', 'Cheese', 'Butter', 'Yogurt', 'Eggs',
        'Cereal', 'Pasta', 'Tea', 'Coffee', 'Soft Drinks',
        'Chips', 'Shampoo', 'Soap'
    ]

    data = {
        "Product": products,
        "Price": np.random.randint(20, 200, size=len(products)),
        "Past_Sales1": np.random.randint(50, 300, size=len(products)),
        "Past_Sales2": np.random.randint(50, 300, size=len(products)),
        "Shelf_Space": np.random.randint(5, 20, size=len(products))
    }

    return pd.DataFrame(data)


# ====================================
# PRODUCT SELECTION
# ====================================
def select_products(df):
    print("\nAvailable Products:")
    for index, product in enumerate(df["Product"]):
        print(f"{index}: {product}")

    user_input = input("\nEnter product numbers separated by commas (example: 0,2,5): ")
    selected_indices = [int(i.strip()) for i in user_input.split(",")]

    selected_df = df.iloc[selected_indices].reset_index(drop=True)

    print("\nSelected Products:")
    print(selected_df[["Product", "Price", "Shelf_Space"]])

    return selected_df


# ====================================
# MAIN PROGRAM
# ====================================
print("==============================================")
print("           RETAIL AI OPTIMIZER")
print("==============================================")

df = create_dataset()
print("\nFull Dataset:")
print(df)

df = select_products(df)

# ====================================
# SEASON INPUT
# ====================================
season_multiplier = {
    "Winter": {"Ice Cream": 0.5, "Soup": 1.5, "Tea": 1.4, "Coffee": 1.3},
    "Summer": {"Ice Cream": 1.8, "Soup": 0.6, "Soft Drinks": 1.6},
    "Rainy": {"Soup": 1.6, "Tea": 1.5}
}

print("\nAvailable Seasons: Winter / Summer / Rainy")
season = input("Enter season: ")

df["Season_Factor"] = df["Product"].apply(
    lambda x: season_multiplier.get(season, {}).get(x, 1)
)

# ====================================
# DISCOUNT INPUT
# ====================================
discount_choice = input("\nIs there any discount? (yes/no): ").lower()

if discount_choice == "yes":
    discount_percent = float(input("Enter discount percentage: "))
else:
    discount_percent = 0

df["Discounted_Price"] = df["Price"] - (df["Price"] * discount_percent / 100)

# ====================================
# DEMAND CALCULATION
# ====================================
df["Demand"] = (
    (df["Past_Sales1"] * 0.6 +
     df["Past_Sales2"] * 0.4 +
     discount_percent * 2)
    * df["Season_Factor"]
)

print("\nDemand Calculated:")
print(df[["Product", "Demand"]])

# ====================================
# MACHINE LEARNING MODEL
# ====================================
X = df[["Price", "Past_Sales1", "Past_Sales2", "Shelf_Space"]]
y = df["Demand"]

if len(df) > 1:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    print("\nSales Prediction Model Trained!")
    print("Mean Absolute Error:", round(mae, 2))

    df["Predicted_Demand"] = model.predict(X)
else:
    df["Predicted_Demand"] = df["Demand"]

# ====================================
# DEMAND GRAPH
# ====================================
plt.figure()
plt.bar(df["Product"], df["Predicted_Demand"])
plt.xlabel("Products")
plt.ylabel("Predicted Demand")
plt.title("Predicted Demand per Product")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ====================================
# PROFIT CALCULATION
# ====================================
df["Cost"] = df["Price"] * 0.6
df["Profit_Per_Unit"] = df["Discounted_Price"] - df["Cost"]
df["Expected_Profit"] = df["Predicted_Demand"] * df["Profit_Per_Unit"]

print("\nProfit Details:")
print(df[["Product", "Predicted_Demand", "Expected_Profit"]])

plt.figure()
plt.bar(df["Product"], df["Expected_Profit"])
plt.xlabel("Products")
plt.ylabel("Expected Profit")
plt.title("Expected Profit per Product")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ====================================
# SHELF OPTIMIZATION (KNAPSACK)
# ====================================
capacity = int(input("\nEnter Total Shelf Capacity: "))

n = len(df)
weights = df["Shelf_Space"].tolist()
profits = df["Expected_Profit"].tolist()

dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]

for i in range(1, n + 1):
    for w in range(capacity + 1):
        if weights[i - 1] <= w:
            dp[i][w] = max(
                profits[i - 1] + dp[i - 1][w - weights[i - 1]],
                dp[i - 1][w]
            )
        else:
            dp[i][w] = dp[i - 1][w]

w = capacity
selected_products = []

for i in range(n, 0, -1):
    if dp[i][w] != dp[i - 1][w]:
        selected_products.append(df["Product"][i - 1])
        w -= weights[i - 1]

print("\nSelected Products for Shelf:")
total_used_space = 0

for product in selected_products:
    product_space = df[df["Product"] == product]["Shelf_Space"].values[0]
    total_used_space += product_space
    print(f"- {product} | Shelf Space: {product_space}")

print("\nMaximum Expected Profit:", round(dp[n][capacity], 2))

# ====================================
# PIE CHART (FIXED)
# ====================================
optimized_df = df[df["Product"].isin(selected_products)]

if not optimized_df.empty:
    plt.figure()
    plt.pie(
        optimized_df["Shelf_Space"],
        labels=optimized_df["Product"],
        autopct='%1.1f%%'
    )
    plt.title("Shelf Space Distribution (Optimized)")
    plt.show()

# ====================================
# SHELF ANALYSIS
# ====================================
print("\nShelf Space Distribution:")
for product in selected_products:
    product_space = df[df["Product"] == product]["Shelf_Space"].values[0]
    percentage = (product_space / capacity) * 100
    print(f"{product} occupies {round(percentage, 2)}% of total shelf space")

print("\nTotal Shelf Space Used:", total_used_space)
print("Total Shelf Capacity:", capacity)
print("Shelf Utilization:", round((total_used_space / capacity) * 100, 2), "%")