from torch.utils.data import Dataset, DataLoader
import pandas as pd
import torch
import os
import numpy as np

class CoolingTowerDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame):
        self.csv = dataframe
        self.y = self.csv["Water Outlet Temp (°C)"].values
        self.x = self.csv[
            [
                "Water Inlet Temp (°C)",
                "Air Temp (°C)",
                "Water Flow Rate (L/s)",
                "Air Velocity (m/s)",
            ]
        ].values

    def __len__(self):
        return len(self.csv)

    def __getitem__(self, index: int):
        x_tensor = torch.from_numpy(self.x[index]).to(torch.float32)
        y_tensor = torch.from_numpy(np.array([self.y[index]])).to(torch.float32)

        return x_tensor, y_tensor


def onehot_encode(df: pd.DataFrame):
    df = df.copy()
    df = pd.get_dummies(df, columns=["System Operational Mode", "Sensor Status"])
    return df

def remove_nan(df: pd.DataFrame):
    df = df.copy()
    df = df.dropna()
    df = df.drop_duplicates()
    return df

def splitDataFrame(path: str, train: float = 0.8):
    df = pd.read_csv(path)
    df = remove_nan(df)
    df = onehot_encode(df)
    df_train = df.sample(frac=train)
    df_test = df.drop(df_train.index)
    return df_train, df_test


def load_dataset(
    path: str = "cooling_tower_dataset.csv", batch_size: int = 256, shuffle: bool = True
):
    df_train, df_test = splitDataFrame(path)
    ds_train = DataLoader(
        CoolingTowerDataset(df_train),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=os.cpu_count() // 2,
    )
    ds_test = DataLoader(
        CoolingTowerDataset(df_test),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=os.cpu_count() // 2,
    )

    return ds_train, ds_test
