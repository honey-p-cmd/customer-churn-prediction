import pandas as pd

SERVICE_COLS = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

def add_features(df):
    df = df.copy()
    df['num_services'] = df[SERVICE_COLS].apply(lambda r: (r == 'Yes').sum(), axis=1)
    df['has_internet'] = (df['InternetService'] != 'No').astype(int)
    df['avg_monthly_spend'] = df['TotalCharges'] / df['tenure'].replace(0, 1)
    return df
