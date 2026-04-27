import os
import pandas as pd

INPUT_FILES = ["old-sensor.csv", "new-sensor.csv"]

for file in INPUT_FILES:
	df = pd.read_csv("raw/"+file, low_memory=False)
	print(f"Shape prior to removing rows with 'start' in any column: {df.shape}")
	# print(df.head())
	df = df[~df.map(lambda x: 'start' in str(x).lower()).any(axis=1)]
	df = df.dropna()
	print(f"Shape after removing rows that contain 'start' in any column: {df.shape}")
	# print(df.head())
	print()

	# rename value_64 and value_65 to temperature and humidity
	df.rename(columns={'value_64': 'temperature'}, inplace=True)
	df.rename(columns={'value_65': 'humidity'}, inplace=True)
	print(df.head())

	if 'x_position' in df.columns:
		df.rename(columns={'x_position': 'robot_x_position'}, inplace=True)
	if 'y_position' in df.columns:
		df.rename(columns={'y_position': 'robot_y_position'}, inplace=True)

	df.to_csv("processed/" + file, index=False)





