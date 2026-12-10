"""Creates sales_data.csv: SAMPLE / SIMULATED data (not real sales)."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42          # fixed seed -> same data every run
N_ROWS = 300       # number of records

# Output file sits next to this script, whatever folder you run it from
OUTPUT_FILE = Path(__file__).parent / "sales_data.csv"

REGIONS = ["North", "South", "East", "West"]

# (Category, Product, base price)
PRODUCTS = [
    ("Electronics", "Headphones", 59.99),
    ("Electronics", "Smartwatch", 149.99),
    ("Electronics", "Tablet", 299.99),
    ("Furniture", "Office Chair", 129.99),
    ("Furniture", "Desk Lamp", 34.99),
    ("Furniture", "Bookshelf", 89.99),
    ("Clothing", "T-Shirt", 19.99),
    ("Clothing", "Jeans", 49.99),
    ("Clothing", "Jacket", 89.99),
    ("Groceries", "Coffee Beans", 12.99),
    ("Groceries", "Olive Oil", 9.99),
    ("Groceries", "Snack Box", 15.99),
    ("Sports", "Yoga Mat", 24.99),
    ("Sports", "Running Shoes", 79.99),
    ("Sports", "Dumbbell Set", 54.99),
]

# Typical profit margin for each category (share of revenue kept as profit)
MARGINS = {
    "Electronics": 0.15,
    "Furniture": 0.25,
    "Clothing": 0.35,
    "Groceries": 0.10,
    "Sports": 0.30,
}


def make_data():
    """Build the DataFrame (table) of simulated sales."""
    rng = np.random.default_rng(SEED)

    # 300 different days picked from all 366 days of 2024 (a leap year), sorted
    all_days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    dates = np.sort(rng.choice(all_days.to_numpy(), size=N_ROWS, replace=False))

    # Pick a random product for each row, then look up its category and price
    picks = rng.integers(0, len(PRODUCTS), size=N_ROWS)
    category = [PRODUCTS[i][0] for i in picks]
    product = [PRODUCTS[i][1] for i in picks]
    base_price = np.array([PRODUCTS[i][2] for i in picks])

    units = rng.integers(1, 21, size=N_ROWS)                        # 1 to 20 units
    unit_price = np.round(base_price * rng.uniform(0.9, 1.1, N_ROWS), 2)
    revenue = np.round(units * unit_price, 2)                       # Units x Price
    margin = np.array([MARGINS[c] for c in category])
    profit = np.round(revenue * margin * rng.uniform(0.8, 1.2, N_ROWS), 2)

    df = pd.DataFrame(
        {
            "Date": pd.to_datetime(dates).strftime("%Y-%m-%d"),
            "Region": rng.choice(REGIONS, size=N_ROWS),
            "Category": category,
            "Product": product,
            "Units_Sold": units,
            "Unit_Price": unit_price,
            "Revenue": revenue,
            "Profit": profit,
        }
    )

    # Make 4 cells empty on purpose (2 in Units_Sold, 2 in Profit)
    # so the dashboard's missing-data handling is really tested
    df["Units_Sold"] = df["Units_Sold"].astype("Int64")   # allows empty cells
    spots = rng.choice(N_ROWS, size=4, replace=False)
    df.loc[spots[:2], "Units_Sold"] = pd.NA
    df.loc[spots[2:], "Profit"] = np.nan
    return df


if __name__ == "__main__":
    data = make_data()
    data.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(data)} rows to {OUTPUT_FILE}")
    print("Missing cells per column:")
    print(data.isna().sum())