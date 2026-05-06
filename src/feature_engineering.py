import holidays

def create_features(df):

    us_holidays = holidays.US()

    # lag features
    df['lag_1'] = df.groupby('State')['Total'].shift(1)
    df['lag_2'] = df.groupby('State')['Total'].shift(2)
    df['lag_4'] = df.groupby('State')['Total'].shift(4)

    # rolling statistics
    df['rolling_mean_4'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(4).mean())
    )

    df['rolling_std_4'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.rolling(4).std())
    )

    # date features
    df['month'] = df['Date'].dt.month
    df['week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['quarter'] = df['Date'].dt.quarter

    # holiday feature
    df['is_holiday'] = df['Date'].apply(
        lambda x: 1 if x in us_holidays else 0
    )

    # remove null rows
    df = df.dropna()

    return df