import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import re

# Function to convert hours since Jan 1 to datetime, using 2025
def hours_to_datetime(hours, base_year=2025):
    try:
        base_date = datetime(base_year, 1, 1)
        return base_date + timedelta(hours=hours)
    except Exception as e:
        print(f"Error in datetime conversion: {e}")
        return None

# Function to classify day as Weekday, Saturday, or Sunday
def classify_day(day):
    if day in ['Saturday', 'Sunday']:
        return day
    else:
        return 'Weekday'

# Function to extract hour from time string
def get_hour(time_str):
    try:
        return int(time_str.split(':')[0])
    except (ValueError, AttributeError) as e:
        print(f"Error parsing time {time_str}: {e}")
        return None

# Function to calculate total grid use in kWh from a charging summary CSV
def calculate_total_grid_use(file_path):
    try:
        df = pd.read_csv(file_path)
        if 'grid_load_kw' not in df.columns:
            print(f"Error: 'grid_load_kw' column missing in {file_path}")
            return None
        # Sum the grid_load_kw and convert to kWh (1-minute intervals)
        total_grid_use_kwh = df['grid_load_kw'].sum() / 60  # Divide by 60 to convert kW-min to kWh
        return total_grid_use_kwh
    except Exception as e:
        print(f"Error calculating grid use from {file_path}: {e}")
        return None

# Function to extract X and BC values from directory name
def extract_x_bc_values(directory):
    try:
        match = re.match(r'X=(\d+)_BC=([\d.]+)', directory)
        if match:
            x_value = int(match.group(1))
            bc_value = float(match.group(2))
            return x_value, bc_value
        else:
            print(f"Error: Directory {directory} does not match expected pattern 'X=<int>_BC=<float>'")
            return None, None
    except Exception as e:
        print(f"Error parsing directory {directory}: {e}")
        return None, None

# Function to save datasets for a given capacity
def save_datasets(df_selected, result_hourly, result_day_type, result_minutely, output_dir, capacity_kwdc):
    try:
        # Scale power columns by capacity_kwdc (relative to 1kWdc)
        df_selected_scaled = df_selected.copy()
        df_selected_scaled['Hourly Data: System power generated (kW)'] *= capacity_kwdc

        result_hourly_scaled = result_hourly.copy()
        result_day_type_scaled = result_day_type.copy()
        result_minutely_scaled = result_minutely.copy()
        result_hourly_scaled['Average_Power_kW'] *= capacity_kwdc
        result_day_type_scaled['Average_Power_kW'] *= capacity_kwdc
        result_minutely_scaled['Average_Power_kW'] *= capacity_kwdc

        # Save datasets
        os.makedirs(output_dir, exist_ok=True)
        df_selected_scaled.to_csv(f'{output_dir}/graphdata_may_26_jun_05_2025_selected.csv', index=False)
        result_hourly_scaled.to_csv(f'{output_dir}/average_power_by_hour.csv', index=False)
        result_day_type_scaled.to_csv(f'{output_dir}/average_power_by_day_type.csv', index=False)
        result_minutely_scaled.to_csv(f'{output_dir}/average_power_1min.csv', index=False)

        print(f"Saved datasets for {capacity_kwdc}kWdc to {output_dir}:")
        print(f"  - graphdata_may_26_jun_05_2025_selected.csv")
        print(f"  - average_power_by_hour.csv")
        print(f"  - average_power_by_day_type.csv")
        print(f"  - average_power_1min.csv")
    except Exception as e:
        print(f"Error saving datasets to {output_dir}: {e}")

def main():
    # Base directories
    base_dir = '../cpt_solar_data/1kWdc'
    solar_data_dir = '../cpt_solar_data'
    
    # Create output directories if they don't exist
    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(solar_data_dir, exist_ok=True)

    # Read the base 1kWdc CSV file
    input_path = f'{solar_data_dir}/graphdata.csv'
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        print(f"Error: CSV file not found at {input_path}")
        return

    # Verify the 'Hours since 00:00 Jan 1' column exists
    if 'Hours since 00:00 Jan 1' not in df.columns:
        print("Error: Column 'Hours since 00:00 Jan 1' not found in CSV. Available columns:", df.columns.tolist())
        return

    # Verify the power column exists
    power_column = 'Hourly Data: System power generated (kW)'
    if power_column not in df.columns:
        print(f"Error: Column {power_column} not found in CSV. Available columns:", df.columns.tolist())
        return

    # Convert hours to datetime
    df['Datetime'] = df['Hours since 00:00 Jan 1'].apply(hours_to_datetime)

    # Check if Datetime column was created successfully
    if df['Datetime'].isnull().any():
        print("Error: Some datetime conversions failed. Check input data.")
        return

    # Extract date, time, and day information
    df['Date'] = df['Datetime'].dt.date
    df['Time_of_Day'] = df['Datetime'].dt.strftime('%H:%M:%S')
    df['Day_of_Week'] = df['Datetime'].dt.day_name()
    df['Day_Type'] = df['Day_of_Week'].apply(classify_day)

    # Select requested columns
    selected_columns = [
        'Hourly Data: System power generated (kW)',
        'Date',
        'Time_of_Day',
        'Day_of_Week',
        'Day_Type'
    ]

    # Verify all selected columns exist
    missing_cols = [col for col in selected_columns if col not in df.columns]
    if missing_cols:
        print(f"Error: Columns {missing_cols} not found in DataFrame. Available columns:", df.columns.tolist())
        return

    df = df[selected_columns + ['Datetime']]

    # Filter for May 26 to June 05, 2025
    start_date = datetime(2025, 5, 26)
    end_date = datetime(2025, 6, 6)  # End date is exclusive to include June 5th
    df_combined = df[(df['Datetime'] >= start_date) & (df['Datetime'] < end_date)][selected_columns]

    # Calculate average power by hour
    df_combined['Hour_of_Day'] = df_combined['Time_of_Day'].apply(get_hour)
    if df_combined['Hour_of_Day'].isnull().any():
        print("Error: Some Time_of_Day values could not be parsed.")
        return

    avg_power = df_combined.groupby('Hour_of_Day')['Hourly Data: System power generated (kW)'].mean().reset_index()
    avg_power = avg_power.rename(columns={'Hourly Data: System power generated (kW)': 'Average_Power_kW'})
    full_df = pd.DataFrame({'Hour_of_Day': range(24)})
    result_hourly = full_df.merge(avg_power, on='Hour_of_Day', how='left').sort_values('Hour_of_Day')

    # Calculate average power by day type and hour
    avg_power_day_type = df_combined.groupby(['Day_Type', 'Hour_of_Day'])['Hourly Data: System power generated (kW)'].mean().reset_index()
    avg_power_day_type = avg_power_day_type.rename(columns={'Hourly Data: System power generated (kW)': 'Average_Power_kW'})
    day_types = ['Weekday', 'Saturday', 'Sunday']
    hours = list(range(24))
    full_index = pd.MultiIndex.from_product([day_types, hours], names=['Day_Type', 'Hour_of_Day'])
    full_df_day_type = pd.DataFrame(index=full_index).reset_index()
    result_day_type = full_df_day_type.merge(avg_power_day_type, on=['Day_Type', 'Hour_of_Day'], how='left').sort_values(['Day_Type', 'Hour_of_Day'])

    # Create minute-by-minute interval data
    minutes = np.arange(0, 24*60, 1)
    hours = minutes / 60.0
    original_hours = result_hourly['Hour_of_Day'].values
    original_power = result_hourly['Average_Power_kW'].values
    interpolated_power = np.interp(hours, original_hours, original_power)

    result_minutely = pd.DataFrame({
        'Time_Minutes': minutes,
        'Hour_Fraction': hours,
        'Average_Power_kW': interpolated_power
    })
    result_minutely['Time'] = result_minutely['Time_Minutes'].apply(
        lambda x: f"{int(x // 60):02d}:{int(x % 60):02d}"
    )
    result_minutely = result_minutely[['Time', 'Average_Power_kW']]

    # Save datasets for 1kWdc
    save_datasets(df_combined, result_hourly, result_day_type, result_minutely, base_dir, capacity_kwdc=1)

    # Net-zero coefficient calculation
    generated_datasets_dir = 'generated_datasets'
    if not os.path.exists(generated_datasets_dir):
        print(f"Error: Directory {generated_datasets_dir} not found")
        return

    # Get list of directories matching X=<int>_BC=<float> pattern
    dataset_dirs = [d for d in os.listdir(generated_datasets_dir) if os.path.isdir(os.path.join(generated_datasets_dir, d))]
    
    for dataset_dir in dataset_dirs:
        x_value, bc_value = extract_x_bc_values(dataset_dir)
        if x_value is None or bc_value is None:
            continue

        # Directory for charging data
        charging_input_dir = f'{generated_datasets_dir}/{dataset_dir}/charging'

        # Read the minutely solar data
        solar_input_path = f'{base_dir}/average_power_1min.csv'
        if not os.path.exists(solar_input_path):
            print(f"Error: CSV file not found at {solar_input_path}")
            continue

        try:
            df_solar = pd.read_csv(solar_input_path)
        except Exception as e:
            print(f"Error reading {solar_input_path}: {e}")
            continue

        # Verify the required columns
        if 'Time' not in df_solar.columns or 'Average_Power_kW' not in df_solar.columns:
            print(f"Error: Required columns 'Time' or 'Average_Power_kW' not found in {solar_input_path}. Available columns:", df_solar.columns.tolist())
            continue

        # Calculate total solar offset in kWh for 1kWdc (1-minute intervals)
        total_solar_offset_kwh = df_solar['Average_Power_kW'].sum() / 60  # Convert kW-min to kWh
        if total_solar_offset_kwh <= 0:
            print("Error: Total solar offset is zero or negative. Cannot calculate net-zero coefficients.")
            continue

        # Process charging summary files
        charging_files = [
            'charging_summary_1min_all_days_no_home_charging.csv',
            'charging_summary_1min_all_days_only_home_charging.csv',
            'charging_summary_1min_all_days_with_home_charging.csv'
        ]
        charging_types = ['no_home_charging', 'only_home_charging', 'with_home_charging']

        print(f"\nNet-Zero Coefficients for X={x_value}, BC={bc_value}:")
        for file, charging_type in zip(charging_files, charging_types):
            file_path = f'{charging_input_dir}/{file}'
            if not os.path.exists(file_path):
                print(f"Error: Charging summary file not found at {file_path}")
                continue

            # Calculate total grid use
            total_grid_use_kwh = calculate_total_grid_use(file_path)
            if total_grid_use_kwh is None:
                print(f"Error: Failed to calculate grid use for {charging_type}")
                continue

            # Calculate net-zero coefficient and round to integer
            net_zero_coefficient = round(total_grid_use_kwh / total_solar_offset_kwh)
            print(f"{charging_type}: {net_zero_coefficient} kWdc")

            # Create directory for this coefficient and charging type
            coefficient_dir = f'{solar_data_dir}/{net_zero_coefficient}kWdc_{charging_type}'
            try:
                # Save scaled datasets for this capacity
                save_datasets(df_combined, result_hourly, result_day_type, result_minutely, coefficient_dir, capacity_kwdc=net_zero_coefficient)
            except Exception as e:
                print(f"Error creating directory or saving datasets to {coefficient_dir}: {e}")

if __name__ == "__main__":
    main()