import sqlite3
import pandas as pd
import os

# Connect to the database
conn = sqlite3.connect("db2/ds2.db")

# Get table names
table_names = [table[0] for table in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()]

# Directory to save data
dir = "synthetic_data"

def get_and_save_data(path: str, sql: str) -> None:
    """
    Get data from the database and save it to a CSV file
    Args:
        path: str - Path to save the data
        sql: str - SQL query to get the data
    Returns:
        None
    """
    try:
        data = pd.read_sql_query(sql, conn)
        data.to_csv(path, index=False)
    except Exception as e:
        print(f"Error getting data from {table_name}: {e}")

# Get data from each table and save it to a CSV file
for table_name in table_names:
    path = os.path.join(dir, f"{table_name}.csv")
    sql = f"SELECT * FROM {table_name}"
    get_and_save_data(path, sql)

conn.close()

# Synthetic data
products = pd.read_csv("synthetic_data/products.csv")
categories = pd.read_csv("synthetic_data/categories.csv")
inventory = pd.read_csv("synthetic_data/inventory.csv")

merged_prod_cat = pd.merge(products, categories, on="category")
merged_prodcat_inventory = pd.merge(merged_prod_cat, inventory, on="prod_id")
merged_prodcat_inventory = merged_prodcat_inventory.drop(columns=["prod_id", "category", "special", "common_prod_id"])

# Check data
# No null values
print(merged_prodcat_inventory.isnull().sum())

# No duplicated values
print(merged_prodcat_inventory.duplicated().sum())

# Save data
merged_prodcat_inventory.to_csv("synthetic_data/merged_data.csv", index=False)