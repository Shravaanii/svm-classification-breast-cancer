# prepare_data.py
# loads the breast cancer data, checks it, encodes the target and makes ONE
# stratified train/test split that every other script uses
#
# run from the project folder:  python src/prepare_data.py

import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE, "data", "breast_cancer.csv")
TRAIN_PATH = os.path.join(BASE, "data", "train.csv")
TEST_PATH = os.path.join(BASE, "data", "test.csv")


def main():
    df = pd.read_csv(RAW_PATH)
    print("shape:", df.shape)
    print("missing values:", df.isnull().sum().sum())
    print("duplicate rows:", df.duplicated().sum())
    print("diagnosis counts:", df["diagnosis"].value_counts().to_dict())

    df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})   # malignant = 1
    df = df.drop(columns="id")

    # split once and save, so feature selection and the models all use the same split
    # and the test set is never touched until the end
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["diagnosis"])
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    print(f"\ntrain: {train.shape} ({train['diagnosis'].mean():.1%} malignant)")
    print(f"test:  {test.shape} ({test['diagnosis'].mean():.1%} malignant)")
    print("saved", TRAIN_PATH, "and", TEST_PATH)


if __name__ == "__main__":
    main()
