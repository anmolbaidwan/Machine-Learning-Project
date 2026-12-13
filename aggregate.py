import pandas as pd

columns = [ #columns to read
    "period",
    "timedelta",
    "bx_gsm",
    "by_gsm",
    "bz_gsm",
    "bt",
    "density",
    "speed",
    "temperature"
]

print("Loading solar_wind.csv...")
sw = pd.read_csv("solar_wind.csv", usecols=columns)
labels = pd.read_csv("labels.csv")


# Convert timedelta to pandas and floor to the hour
sw["timedelta"] = pd.to_timedelta(sw["timedelta"])
sw["hour_td"] = sw["timedelta"].dt.floor("h")
labels["timedelta"] = pd.to_timedelta(labels["timedelta"])

#Aggregate into hourly periods instead of minutely
print("Aggregating to hourly intervals...")
sw_hourly = sw.groupby(["period", "hour_td"], as_index=False).agg(
    bx_gsm_mean=("bx_gsm", "mean"),
    by_gsm_mean=("by_gsm", "mean"),
    bz_gsm_mean=("bz_gsm", "mean"),
    bz_gsm_min=("bz_gsm", "min"),
    bt_mean=("bt", "mean"),
    density_mean=("density", "mean"),
    speed_mean=("speed", "mean"),
    speed_max=("speed", "max"),
    temp_mean=("temperature", "mean")
)

sw_hourly = sw_hourly.rename(columns={"hour_td": "timedelta"})

sw_hourly = pd.merge(sw_hourly, labels, on=["period", "timedelta"], how="inner") #inner join
sw_hourly = sw_hourly.sort_values(["period", "timedelta"]).reset_index(drop=True) 
sw_hourly["dst_next_hour"] = sw_hourly.groupby("period")["dst"].shift(-1) #shift all dst values by 1, to have next hours dst with current hour data
sw_hourly = sw_hourly.drop(columns=["dst"]).dropna()

sw_hourly["Geo_Storm"] = sw_hourly["dst_next_hour"].apply( #create Geo_Storm target attribute
    lambda x: "Storm" if x <= -50 else "Quiet"
)

train_parts = []
test_parts = []
for i, group in sw_hourly.groupby("period"): #take the first 80% of train_a, train_b, and train_c for the training dataset
    split_idx = int(len(group) * 0.80)
    train_parts.append(group.iloc[:split_idx])
    test_parts.append(group.iloc[split_idx:])

drop_cols = ["period", "timedelta", "dst_next_hour"] #columns that are not needed in the final datasets
train_df = pd.concat(train_parts, ignore_index=True).drop(columns=drop_cols).reset_index(drop=True)
test_df = pd.concat(test_parts, ignore_index=True).drop(columns=drop_cols).reset_index(drop=True)

test_df.to_csv("testing_data.csv", index=False)
print("Test Rows:", len(test_df))
train_df.to_csv("training_data.csv", index=False)
print("Train Rows:", len(train_df))
print("Number of Rows Removed due to missing values:", len(labels) - len(sw_hourly))
print("Percentage of Rows Removed due to missing values:", round((len(labels) - len(sw_hourly))/len(labels) * 100, 2), "%")