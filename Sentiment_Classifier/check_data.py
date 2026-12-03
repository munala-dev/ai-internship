# Load the dataset and check that it looks right
import pandas as pd  # pandas = library for working with tables

# Read the CSV file into a DataFrame (a DataFrame is just a table in Python)
df = pd.read_csv("dataset.csv")

# shape = (number of rows, number of columns)
print("Shape:", df.shape)

# Count how many sentences each class has
print("\nCounts per class:")
print(df["sentiment"].value_counts())

# Show the first 3 rows to see how it looks
print("\nFirst 3 rows:")
print(df.head(3))