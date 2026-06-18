import pandas as pd
import os


CSV_PATH = "processed/new-sensor.csv"
IMAGE_DIR = "frames/"
FILENAME_COLUMN = "frame_filename"

DRY_RUN = False

def clean_image_dir():
	"""
	Deletes images from a directory if their filename is not found
	in a specified column of a CSV file.
	"""
	# --- Step 1: Read the CSV and get the set of filenames to keep ---
	try:
		df = pd.read_csv(CSV_PATH)
	except FileNotFoundError:
		print(f"Error: The CSV file was not found at '{CSV_PATH}'")
		return

	if FILENAME_COLUMN not in df.columns:
		print(f"Error: Column '{FILENAME_COLUMN}' not found in the CSV file.")
		print(f"Available columns are: {list(df.columns)}")
		return

	# Create a set for fast lookups.
	# .dropna() removes any empty cells from the column.
	filenames_to_keep = set(df[FILENAME_COLUMN].dropna())
	print(f"Found {len(filenames_to_keep)} unique filenames to keep in '{os.path.basename(CSV_PATH)}'.")

	# --- Step 2: Get all files in the image directory ---
	try:
		# Get a list of all entries in the directory
		all_entries_in_dir = os.listdir(IMAGE_DIR)
		# Filter this list to include only files, not subdirectories
		image_files_in_dir = [f for f in all_entries_in_dir if os.path.isfile(os.path.join(IMAGE_DIR, f))]
	except FileNotFoundError:
		print(f"Error: The image directory was not found at '{IMAGE_DIR}'")
		return

	print(f"Found {len(image_files_in_dir)} files in the directory '{IMAGE_DIR}'.")
	print("-" * 30)

	# --- Step 3: Compare and delete ---
	deleted_count = 0
	kept_count = 0

	if DRY_RUN:
		print("--- DRY RUN MODE: No files will be deleted. ---")
	else:
		print("--- DELETE MODE: Files will be permanently deleted. ---")


	for filename in image_files_in_dir:
		if filename in filenames_to_keep:
			# This file is in our CSV, so we keep it.
			kept_count += 1
		else:
			# This file is NOT in the CSV, so we delete it.
			file_path_to_delete = os.path.join(IMAGE_DIR, filename)
			deleted_count += 1
			if DRY_RUN:
				print(f"[Dry Run] Would delete: {file_path_to_delete}")
			else:
				try:
					os.remove(file_path_to_delete)
					print(f"Deleted: {file_path_to_delete}")
				except OSError as e:
					print(f"Error deleting {file_path_to_delete}: {e}")

	# --- Step 4: Final Summary ---
	print("-" * 30)
	print("--- Summary ---")
	print(f"Files kept: {kept_count}")
	if DRY_RUN:
		print(f"Files that would be deleted: {deleted_count}")
		print("\nTo delete these files, change DRY_RUN to False and run the script again.")
	else:
		print(f"Files permanently deleted: {deleted_count}")

if __name__ == "__main__":
	clean_image_dir()