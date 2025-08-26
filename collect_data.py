import pandas as pd
import numpy as np
import os
import argparse

def collect_run_data(battery_range):
    """
    Collects key metrics from a simulation run and appends them to a results file.
    """
    print(f"\n--- Collecting data for range: {battery_range} km ---")

    # --- Define file paths ---
    charging_data_path = '../battery_charging_logs/charging_load_per_minute.csv'
    trip_data_path = 'trips_random_allocation.csv'
    solar_data_path = '../cpt_solar_data/1kWdc/average_power_1min.csv'
    results_path = 'results.csv'
    
    # --- Load data ---
    try:
        df_charge = pd.read_csv(charging_data_path, index_col=0, parse_dates=True)
        df_trips = pd.read_csv(trip_data_path)
        df_solar = pd.read_csv(solar_data_path)
    except FileNotFoundError as e:
        print(f"❌ Error: Could not load data file. {e}")
        return

    # --- Calculate Fleet-wide Stats ---
    fleet_size = df_trips['bike_id'].nunique()
    total_distance = df_trips['distance_km'].sum()
    num_days = (df_trips['date'].max(), df_trips['date'].min())
    num_days = (pd.to_datetime(num_days[0]) - pd.to_datetime(num_days[1])).days + 1
    avg_daily_dist_per_bike = total_distance / fleet_size / num_days if fleet_size and num_days else 0

    # --- Calculate Solar Scaling Factor (to match logic in simulation) ---
    # This is hardcoded in the sim scripts, so we reflect that here.
    solar_scale_factor = 160
    
    # --- Prepare Solar Data ---
    df_solar['time'] = pd.to_datetime(df_solar['Time'], format='%H:%M').dt.time
    solar_profile = df_solar.set_index('time')['Average_Power_kW']
    # Apply the same 2-hour shift as the simulation
    shifted_solar_values = np.roll(solar_profile.values, 120)
    shifted_solar_values[:120] = 0
    scaled_solar_gen = pd.Series(shifted_solar_values, index=solar_profile.index) * solar_scale_factor
    
    total_solar_energy_available_per_day = scaled_solar_gen.sum() / 60
    
    # --- Analyze each approach ---
    results = []
    for i in range(1, 5):
        print(f"Analyzing Approach {i}...")
        
        # --- Resource Needs ---
        max_chargers_needed = df_charge[f'chargers_in_use_app_{i}'].max()
        max_batteries_needed = df_charge[f'total_batteries_in_system_app_{i}'].max()
        
        # --- Energy Metrics ---
        grid_load = df_charge[f'grid_load_app_{i}']
        total_energy_consumed = grid_load.sum() / 60 # kWh
        
        # --- Off-Peak Charging Percentage ---
        off_peak_load = grid_load.between_time('22:00', '05:59')
        off_peak_energy = off_peak_load.sum() / 60
        off_peak_percentage = (off_peak_energy / total_energy_consumed) * 100 if total_energy_consumed > 0 else 0
        
        # --- Solar Harnessed Percentage (User's Definition) ---
        # This metric is most relevant for Approach 3, but we can calculate for all
        grid_load_by_time = grid_load.groupby(grid_load.index.time).mean()
        
        # Align with solar profile
        aligned_load, aligned_solar = grid_load_by_time.align(scaled_solar_gen, fill_value=0)
        
        # Find the energy covered by solar
        energy_from_solar = np.minimum(aligned_load, aligned_solar).sum() / 60
        
        solar_harnessed_pct = (energy_from_solar / total_solar_energy_available_per_day) * 100 if total_solar_energy_available_per_day > 0 else 0

        results.append({
            'approach': i,
            'range_km': battery_range,
            'fleet_size': fleet_size,
            'avg_daily_dist_per_bike_km': round(avg_daily_dist_per_bike, 2),
            'max_batteries_needed': max_batteries_needed,
            'max_chargers_needed': max_chargers_needed,
            'solar_harnessed_pct': round(solar_harnessed_pct, 2),
            'off_peak_charging_pct': round(off_peak_percentage, 2)
        })

    # --- Save results ---
    df_results = pd.DataFrame(results)
    
    if not os.path.exists(results_path):
        df_results.to_csv(results_path, index=False)
        print(f"✅ Results file created: {results_path}")
    else:
        df_results.to_csv(results_path, mode='a', header=False, index=False)
        print(f"✅ Results appended to: {results_path}")

def main():
    parser = argparse.ArgumentParser(description="Collect and summarize simulation run data.")
    parser.add_argument('--range', type=int, required=True, help='The battery range in km for this simulation run.')
    args = parser.parse_args()
    
    collect_run_data(args.range)

if __name__ == "__main__":
    main()