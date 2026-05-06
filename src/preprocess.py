import pandas as pd

def load_and_preprocess(filepath):

    # load dataset
    df = pd.read_csv(filepath)

    # convert date column
    df['Date'] = pd.to_datetime(
        df['Date'],
        format='mixed',
        dayfirst=True
    )

    # sort values
    df = df.sort_values(['State', 'Date'])

    # clean Total column
    df['Total'] = (
        df['Total']
        .astype(str)
        .str.replace(',', '')
        .astype(float)
    )

    # fill missing values
    df['Total'] = df['Total'].ffill()

    return df