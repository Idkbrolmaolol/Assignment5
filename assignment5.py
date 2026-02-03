import pandas as pd

train = pd.DataFrame({
    "age": [25, None, 40, 33],
    "city": ["NY", "SF", None, "NY"],
})

test = pd.DataFrame({
    "age": [None, 50],
    "city": ["SF", None],
})

def fit_imputer(train_df, num_cols, cat_cols):
    medians = {}
    modes = {}

    for c in num_cols:
        medians[c] = train_df[c].median()

    for c in cat_cols:
        vc = train_df[c].dropna().value_counts()
        modes[c] = vc.index[0] if len(vc) > 0 else None

    return {"medians": medians, "modes": modes, "num_cols": num_cols, "cat_cols": cat_cols}

def transform_imputer(df, params, add_indicators=True):
    df2 = df.copy()

    if add_indicators:
        for c in params["num_cols"] + params["cat_cols"]:
            df2[c + "_missing"] = df2[c].isna().astype(int)

    for c in params["num_cols"]:
        df2[c] = df2[c].fillna(params["medians"][c])

    for c in params["cat_cols"]:
        fill = params["modes"][c]
        df2[c] = df2[c].fillna(fill)

    return df2

params = fit_imputer(train, num_cols=["age"], cat_cols=["city"])

test_no_ind = transform_imputer(test, params, add_indicators=False)
test_with_ind = transform_imputer(test, params, add_indicators=True)

print("No indicators:")
print(test_no_ind)
print("\nWith indicators:")
print(test_with_ind)