import sqlite3
from typing import Tuple
import pandas as pd

# Connect to the database and load data
def load_source_tables(db_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Connect to the database and load data
    Args:
        db_path - str: Path to the database
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]: Interactions, products, customers and inventory dataframes
    """
    conn = sqlite3.connect(db_path)

    # Load interactions table
    interactions = pd.read_sql_query(
        """
        SELECT
            CAST(o.customerid AS TEXT) AS user_id,
            CAST(ol.prod_id AS TEXT) AS item_id,
            DATE(o.orderdate) AS ts,
            COALESCE(ol.quantity, 1) AS qty
        FROM orders o
        JOIN orderlines ol ON o.orderid = ol.orderid
        """,
        conn,
    )

    # Load products table
    products = pd.read_sql_query(
        """
        SELECT
            CAST(prod_id AS TEXT) AS item_id,
            CAST(category AS TEXT) AS category_id,
            CAST(price AS REAL) AS price,
            actor,
            special
        FROM products
        """,
        conn,
    )

    # Load customers table
    customers = pd.read_sql_query(
        """
        SELECT
            CAST(customerid AS TEXT) AS user_id,
            age,
            income
        FROM customers
        """,
        conn,
    )

    # Load inventory table
    inventory = pd.read_sql_query(
        """
        SELECT
            CAST(prod_id AS TEXT) AS item_id,
            quan_in_stock,
            sales
        FROM inventory
        """,
        conn,
    )

    conn.close()
    return interactions, products, customers, inventory

# Split interactions by user and time
def temporal_split_by_user(interactions: pd.DataFrame, min_user_interactions: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    interactions = interactions.copy()
    interactions["ts"] = pd.to_datetime(interactions["ts"], errors="coerce")
    interactions = interactions.dropna().sort_values("ts")

    train_parts, test_parts = [], []
    for _, df_u in interactions.groupby("user_id"):
        df_u = df_u.sort_values("ts")
        if len(df_u) < min_user_interactions:
            continue
        split = int(len(df_u) * 0.8)
        train_parts.append(df_u.iloc[:split])
        test_parts.append(df_u.iloc[split:])

    if not train_parts or not test_parts:
        raise ValueError("Not enough interactions after per-user split.")

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    return train, test
