import pandas as pd
import os

def split_and_sort_bike_data(input_file="trips_random_allocation.csv", output_dir="bike_datasets"):
    """
    Reads a CSV file of bike trip data, splits it into separate files for each
    bike_id, and sorts each file by date and time.
    """
    # --- 1. Ensure output directory exists ---
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: '{output_dir}'")

    # --- 2. Read the main dataset ---
    try:
        df = pd.read_csv(input_file)
        print(f"Successfully loaded '{input_file}'")
    except FileNotFoundError:
        print(f"Error: The file '{input_file}' was not found. Please make sure it's in the same directory as the script.")
        return

    # --- 3. Create a sortable datetime column ---
    # We combine 'date' and 'start_time' to create a proper datetime object
    # that pandas can sort correctly.
    df['datetime'] = pd.to_datetime(df['date'] + ' ' + df['start_time'])

    # --- 4. Get a list of unique bike IDs ---
    unique_bike_ids = df['bike_id'].unique()
    print(f"Found data for {len(unique_bike_ids)} unique bikes: {sorted(unique_bike_ids)}")

    # --- 5. Process each bike ID ---
    for bike_id in unique_bike_ids:
        print(f"Processing bike_id: {bike_id}...")

        # Filter the DataFrame to get data for the current bike only
        bike_df = df[df['bike_id'] == bike_id].copy()

        # Sort the filtered data by the datetime column (oldest to newest)
        bike_df_sorted = bike_df.sort_values(by='datetime')

        # Drop the temporary 'datetime' column as it's not in the original format
        bike_df_sorted = bike_df_sorted.drop(columns=['datetime'])

        # Define the output filename and path
        output_filename = f"bike_{bike_id}_data.csv"
        output_path = os.path.join(output_dir, output_filename)

        # Save the sorted data to its own CSV file
        # `index=False` prevents pandas from writing the DataFrame index to the file
        bike_df_sorted.to_csv(output_path, index=False)
        print(f" -> Saved sorted data to '{output_path}'")

    print("\nProcessing complete.")

# --- Main execution block ---
if __name__ == "__main__":
    # Run the main function to split and sort the data.
    # This script assumes 'trips_random_allocation.csv' already exists.
    split_and_sort_bike_data(input_file="trips_random_allocation.csv", output_dir="../separated_data")
