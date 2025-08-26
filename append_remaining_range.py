import pandas as pd
import os
import numpy as np
import uuid
import argparse

# --- Configuration Variables ---
### MODIFICATION ###
# The static threshold is no longer the primary driver for swapping.
# The new logic uses a dynamic 'distance to station'.
battery_swap_threshold_soc = 0

### MODIFICATION ###
# Path to the data file for sampling trip distances to swapping stations.
SAMPLING_DATA_PATH = 'trips_random_allocation.csv'

# --- Global Variables ---
input_dir = '../separated_data'
output_dir = '../appended_range_remaining'
warnings_list = []

### MODIFICATION ###
# The function now accepts 'trip_distances_for_sampling' and no longer needs 'swap_threshold_km'.
def calculate_rr_app_1(df, battery_range, trip_distances_for_sampling):
    """
    Approach 1: Continuous operation. Battery is carried over day-to-day.
    A swap occurs before a trip if the combined distance of the current and next trip
    would leave the battery with less range than needed to reach the next swap station.
    """
    # Initialize columns
    df['rr_app_1'] = 0.0
    df['battery_swap_rr_app_1'] = 0
    df['swapped_remaining_range_rr_app_1'] = 0.0
    df['distance_to_station_app_1'] = 0.0  # New column for the dynamic threshold

    df['date'] = pd.to_datetime(df['date'])

    current_range = battery_range  # Start with full range
    # Sample the initial distance required to get to the first swap station
    distance_to_station = np.random.choice(trip_distances_for_sampling)

    for i in range(len(df)):
        if i > 0:
            if df.iloc[i]['date'].date() != df.iloc[i-1]['date'].date():
                # Carry over range from the previous day. No new battery, so no re-sampling of distance.
                current_range = df.iloc[i-1]['rr_app_1']

        range_before_trip = current_range

        # Look ahead to the next trip to decide if a swap is needed *before* the current trip
        swap_before = False
        if i < len(df) - 1:
            next_trip_distance = df.iloc[i + 1]['distance_km']
            # The effective threshold is the dynamically sampled distance to the next station
            swap_threshold_km = distance_to_station
            potential_range_after_next = current_range - df.iloc[i]['distance_km'] - next_trip_distance
            
            # Swap if projected range falls below the distance needed to get to the station
            if potential_range_after_next < swap_threshold_km:
                swap_before = True

        if swap_before:
            df.iloc[i, df.columns.get_loc('battery_swap_rr_app_1')] = 1
            df.iloc[i, df.columns.get_loc('swapped_remaining_range_rr_app_1')] = range_before_trip
            current_range = battery_range  # Battery is swapped, so range is full
            # After a swap, the bike is at a new station, so sample a new distance for the next leg
            distance_to_station = np.random.choice(trip_distances_for_sampling)

        # Subtract distance traveled for the current trip
        current_range -= df.iloc[i]['distance_km']

        if current_range < 0:
            warning = {
                'warning_id': str(uuid.uuid4()), 'approach': 'rr_app_1', 'bike_id': df.iloc[i]['bike_id'],
                'index': i, 'date': str(df.iloc[i]['date']), 'negative_range': current_range
            }
            warnings_list.append(warning)
            current_range = 0.0

        # At the end of the last trip, a swap is performed to prepare for the next operational day.
        if i == len(df) - 1 and not swap_before:
            df.iloc[i, df.columns.get_loc('battery_swap_rr_app_1')] = 1
            df.iloc[i, df.columns.get_loc('swapped_remaining_range_rr_app_1')] = current_range

        # Record the state at the end of the trip
        df.iloc[i, df.columns.get_loc('rr_app_1')] = current_range
        df.iloc[i, df.columns.get_loc('distance_to_station_app_1')] = distance_to_station

    return df

### MODIFICATION ###
# The function now accepts 'trip_distances_for_sampling' and no longer needs 'swap_threshold_km'.
# The logic for 'battery_swap_rr_app_2' has been changed to use '2' for a home charge.
def calculate_rr_app_2(df, battery_range, trip_distances_for_sampling):
    """
    Approach 2: Daily reset. Battery is full at the start of each day.
    A swap (flag=1) occurs proactively if the next trip would drain the battery below the level
    needed to reach a swap station. At the end of the day, the battery is taken home
    for charging (flag=2) to be full for the next day.
    """
    # Initialize columns
    df['rr_app_2'] = 0.0
    df['battery_swap_rr_app_2'] = 0
    df['swapped_remaining_range_rr_app_2'] = 0.0
    df['distance_to_station_app_2'] = 0.0  # New column for the dynamic threshold

    df['date'] = pd.to_datetime(df['date'])

    current_range = battery_range  # Start with full range
    distance_to_station = np.random.choice(trip_distances_for_sampling)

    for i in range(len(df)):
        swap_before = False
        
        # New day: reset range and sample a new distance to station, as the bike starts fresh
        if i > 0 and df.iloc[i]['date'].date() != df.iloc[i-1]['date'].date():
            current_range = battery_range
            distance_to_station = np.random.choice(trip_distances_for_sampling)

        range_before_trip = current_range

        # Look ahead to the next trip *on the same day* to decide if a swap is needed
        if i < len(df) - 1 and (df.iloc[i]['date'].date() == df.iloc[i + 1]['date'].date()):
            next_trip_distance = df.iloc[i + 1]['distance_km']
            swap_threshold_km = distance_to_station
            potential_range_after_next = current_range - df.iloc[i]['distance_km'] - next_trip_distance
            
            if potential_range_after_next < swap_threshold_km:
                swap_before = True

        if swap_before:
            # Flag for a mid-day swap at a station
            df.iloc[i, df.columns.get_loc('battery_swap_rr_app_2')] = 1
            df.iloc[i, df.columns.get_loc('swapped_remaining_range_rr_app_2')] = range_before_trip
            current_range = battery_range  # Battery is swapped
            distance_to_station = np.random.choice(trip_distances_for_sampling)

        # Subtract distance traveled for the current trip
        current_range -= df.iloc[i]['distance_km']

        if current_range < 0:
            warning = {
                'warning_id': str(uuid.uuid4()), 'approach': 'rr_app_2', 'bike_id': df.iloc[i]['bike_id'],
                'index': i, 'date': str(df.iloc[i]['date']), 'negative_range': current_range
            }
            warnings_list.append(warning)
            current_range = 0.0

        # At the end of the day's trips, the battery is put on charge at home (flag=2) to reset for the next day.
        is_last_trip_of_day = (i == len(df) - 1) or (df.iloc[i]['date'].date() != df.iloc[i + 1]['date'].date())
        
        if is_last_trip_of_day and not swap_before:
            # Flag for home charge
            df.iloc[i, df.columns.get_loc('battery_swap_rr_app_2')] = 2
            df.iloc[i, df.columns.get_loc('swapped_remaining_range_rr_app_2')] = current_range

        # Record the state at the end of the trip
        df.iloc[i, df.columns.get_loc('rr_app_2')] = current_range
        df.iloc[i, df.columns.get_loc('distance_to_station_app_2')] = distance_to_station

    return df

def main():
    """Main function to parse arguments and process files."""
    parser = argparse.ArgumentParser(description="Process bike trip data to calculate remaining battery range.")
    parser.add_argument(
        '--range', type=float, required=True, dest='singular_battery_range_km',
        help='The range of a single fully charged battery in kilometers (km).'
    )
    args = parser.parse_args()
    singular_battery_range_km = args.singular_battery_range_km
    
    ### MODIFICATION ###
    # Load the trip distances for sampling from the external file.
    try:
        sampling_df = pd.read_csv(SAMPLING_DATA_PATH)
        if 'distance_km' not in sampling_df.columns:
            print(f"Error: 'distance_km' column not found in {SAMPLING_DATA_PATH}. Exiting.")
            return
        trip_distances_for_sampling = sampling_df['distance_km'].dropna().tolist()
        if not trip_distances_for_sampling:
            print(f"Error: No valid distances found for sampling in {SAMPLING_DATA_PATH}. Exiting.")
            return
        print(f"✅ Successfully loaded {len(trip_distances_for_sampling)} distances for sampling.")
    except FileNotFoundError:
        print(f"Error: Sampling data file not found at {SAMPLING_DATA_PATH}. Exiting.")
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Main Processing Loop ---
    print(f"\nProcessing started with a battery range of {singular_battery_range_km} km...")
    for filename in os.listdir(input_dir):
        if filename.endswith('.csv'):
            input_file = os.path.join(input_dir, filename)
            df = pd.read_csv(input_file)
            
            df['start_datetime'] = pd.to_datetime(df['date'] + ' ' + df['start_time'])
            df = df.sort_values('start_datetime').reset_index(drop=True)
            
            ### MODIFICATION ###
            # Pass the list of sampling distances to the calculation functions.
            df = calculate_rr_app_1(df, singular_battery_range_km, trip_distances_for_sampling)
            df = calculate_rr_app_2(df, singular_battery_range_km, trip_distances_for_sampling)
            
            df = df.drop(columns=['start_datetime'])
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
            
            output_file = os.path.join(output_dir, filename)
            df.to_csv(output_file, index=False)
            print(f'Processed and saved: {output_file}')

    # --- Print summary of warnings ---
    print("\n=== Negative Range Warnings Summary ===")
    if warnings_list:
        warnings_df = pd.DataFrame(warnings_list)
        for _, warning in warnings_df.iterrows():
            print(f"Warning ID: {warning['warning_id']}")
            print(f"  Approach: {warning['approach']}")
            print(f"  Bike ID: {warning['bike_id']}")
            print(f"  Index: {warning['index']}")
            print(f"  Date: {warning['date']}")
            print(f"  Negative Range Detected: {warning['negative_range']:.2f} km (set to 0.0)")
            print("-" * 50)
        print(f"Total Warnings: {len(warnings_list)}")
    else:
        print("No negative range warnings detected. 👍")

if __name__ == "__main__":
    main()