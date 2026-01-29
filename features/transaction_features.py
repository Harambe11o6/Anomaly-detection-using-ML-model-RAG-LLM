import pandas as pd
import numpy as np

def add_amount_features(df):
    df["amount_log"] = np.log1p(df["Amount"])
    df["amount_zscore"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
    return df

def add_velocity_features(df):
    df = df.sort_values("Time")
    df["tx_count_1min"] = df["Time"].rolling(60).count()
    df["tx_count_1hr"] = df["Time"].rolling(3600).count()
    return df

def build_features(df):
    df = add_amount_features(df)
    df = add_velocity_features(df)
    df = df.fillna(0)
    return df
