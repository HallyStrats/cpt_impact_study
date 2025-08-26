import pandas as pd
import matplotlib.pyplot as plt
import os
import math
import numpy as np

# --- Fleet Statistics Calculation ---

def calculate_fleet_stats(file_path, efficiency_km_per_kWh=28.94):
    """
    Calculates fleet statistics from a raw trip data CSV file.

    Args:
        file_path (str): The path to the input CSV file.
        efficiency_km_per_kWh (float): The vehicle's energy efficiency in km/kWh.

    Returns:
        tuple: A tuple containing avg bikes/day, energy/bike/day (kWh), and total fleet size.
               Returns (None, None, None) if the file cannot be read or is empty.
    """
    try:
        df = pd.read_csv(file_path)
        if df.empty:
            print("Warning: The trip data CSV file is empty.")
            return None, None, None
    except FileNotFoundError:
        print(f"Error: The trip data file '{file_path}' was not found.")
        return None, None, None

    total_fleet_size = df['bike_id'].nunique()

    df['date'] = pd.to_datetime(df['date'])
    daily_unique_bikes = df.groupby(df['date'].dt.date)['bike_id'].nunique()
    
    if daily_unique_bikes.empty:
        return 0, 0, total_fleet_size
    
    num_days = len(daily_unique_bikes)
    avg_bikes_per_day = daily_unique_bikes.mean()

    total_distance_km = df['distance_km'].sum()
    total_energy_kWh = total_distance_km / efficiency_km_per_kWh
    
    if avg_bikes_per_day > 0 and num_days > 0:
        energy_per_bike_kWh = (total_energy_kWh / num_days) / avg_bikes_per_day
    else:
        energy_per_bike_kWh = 0
    
    return avg_bikes_per_day, energy_per_bike_kWh, total_fleet_size

# --- Main Plotting Function ---

def process_and_generate_plots(df_charge, df_solar, base_save_name, avg_bikes_per_day, energy_per_bike, fleet_size):
    """
    Analyzes charging data for all approaches and generates separate plots for specified groups.
    - Plot 1: Approaches 1 & 2
    - Plot 2: Approaches 3 & 4
    - Plot 3: All Approaches (1, 2, 3, & 4)
    All plot lines (min, max, avg) are calculated after removing the first day of data.
    """
    plt.rcParams.update({'font.size': 15})
    
    # --- Data Processing ---
    df_charge['datetime'] = pd.to_datetime(df_charge.iloc[:, 0])
    
    # --- Exclude the first day of data for all plot line calculations ---
    first_day = df_charge['datetime'].dt.date.min()
    df_plot_data = df_charge[df_charge['datetime'].dt.date > first_day].copy()
    
    if df_plot_data.empty:
        print("Warning: Only one day of data found. All plot lines will be calculated using all available data.")
        df_plot_data = df_charge.copy() # Fallback to the original dataframe
    
    df_plot_data['time'] = df_plot_data['datetime'].dt.time
    time_groups = df_plot_data.groupby('time')

    # Solar data processing
    solar_energy_1kwdc = df_solar['Average_Power_kW'].sum() / 60
    solar_power_scaled = df_solar['Average_Power_kW'].copy()
    solar_power_scaled.index = pd.to_datetime(df_solar['Time'], format='%H:%M').dt.time
    
    approaches = {}
    colors = {1: '#FF8C00', 2: '#1E90FF', 3: '#32CD32', 4: '#9400D3'} 
    labels = {1: 'Swapping Only (Unmanaged)', 2: 'Swapping & Overnight (Unmanaged)', 3: 'Swapping Only (Solar-Following)', 4: 'Swapping & Overnight (Off-Peak Balancing)'}
    
    # Process all available approaches (1, 2, 3, and 4)
    for i in [1, 2, 3, 4]: 
        load_col_name = f'grid_load_app_{i}'
        battery_col_name = f'batteries_on_charge_app_{i}'
        
        if load_col_name in df_charge.columns:
            approaches[i] = {
                'avg': time_groups[load_col_name].mean(),
                'max': time_groups[load_col_name].max(),
                'min': time_groups[load_col_name].min()
            }
            approaches[i]['energy'] = approaches[i]['avg'].sum() / 60
            if battery_col_name in df_charge.columns:
                approaches[i]['chargers_needed'] = df_charge[battery_col_name].max()
            else:
                approaches[i]['chargers_needed'] = None

    if not approaches:
        print("❌ Error: No 'grid_load_app_X' columns found.")
        return

    # --- Solar Scaling and Load Calculation ---
    original_solar_index = solar_power_scaled.index
    shifted_solar_values = np.roll(solar_power_scaled.values, 120)
    shifted_solar_values[:120] = 0
    solar_power_scaled = pd.Series(shifted_solar_values, index=original_solar_index)
    
    max_load_energy = max(d['energy'] for d in approaches.values()) if approaches else 0
    scale = 160
    solar_power_scaled *= scale
    print(f"Solar system scaled to meet max demand: {scale} kWdc system\n")
    
    print("--- Energy Consumption & Grid Interaction ---")
    for i, data in approaches.items():
        aligned_load, aligned_solar = data['avg'].align(solar_power_scaled, fill_value=0)
        
        data['eff_avg'] = aligned_load - aligned_solar
        data['eff_energy'] = data['eff_avg'].sum() / 60
        
        covered_load = np.minimum(aligned_load, aligned_solar)
        covered_energy = covered_load.sum() / 60
        
        total_charge_energy = data['energy']
        data['solar_offset_pct'] = (covered_energy / total_charge_energy) * 100 if total_charge_energy > 0 else 0
        
        print(f"Approach {i} ({labels.get(i)}) - Daily Energy: {data['energy']:.2f} kWh | Net Grid Energy: {data['eff_energy']:.2f} kWh | Solar Offset: {data['solar_offset_pct']:.2f}%")

    print("-" * 45)

    # --- Nested Plotting Function ---
    def create_plot(approaches_to_plot, save_path):
        """Helper function to generate a single plot for a subset of approaches."""
        fig, ax1 = plt.subplots(figsize=(18.5, 9))
        x = np.arange(0, 24 * 60)

        # --- Conditional Tariff Shading and Solar Plotting for App 3 & 4 ---
        if 3 in approaches_to_plot or 4 in approaches_to_plot:
            # Calculate the solar profile first, as it's the shading boundary.
            solar_per_bike = solar_power_scaled / avg_bikes_per_day if avg_bikes_per_day > 0 else solar_power_scaled

            # Peak Tariffs (darker grey) - Shade from the solar line up to the top.
            ax1.fill_between(x, solar_per_bike, 1.6, where=(x >= 360) & (x < 480), 
                             color='darkgrey', alpha=0.5, label='Peak Tariff', zorder=0)
            ax1.fill_between(x, solar_per_bike, 1.6, where=(x >= 1020) & (x < 1200), 
                             color='darkgrey', alpha=0.5, zorder=0)
            
            # Standard Tariffs (lighter grey) - Shade from the solar line up to the top.
            ax1.fill_between(x, solar_per_bike, 1.6, where=(x >= 480) & (x < 1020), 
                             color='lightgrey', alpha=0.5, label='Standard Tariff', zorder=0)
            ax1.fill_between(x, solar_per_bike, 1.6, where=(x >= 1200) & (x < 1320), 
                             color='lightgrey', alpha=0.5, zorder=0)

            # Plot the solar profile line itself, with a high zorder to ensure it's at the front.
            ax1.plot(x, solar_per_bike, color='gold', linewidth=3.5, label=f'Solar Generation (Annual Net-Zero)', zorder=4, linestyle='--')

        
        filtered_approaches = {i: approaches[i] for i in approaches_to_plot if i in approaches}

        for i, data in filtered_approaches.items():
            avg_per_bike = data['avg'] / avg_bikes_per_day if avg_bikes_per_day > 0 else data['avg']
            max_per_bike = data['max'] / avg_bikes_per_day if avg_bikes_per_day > 0 else data['max']
            min_per_bike = data['min'] / avg_bikes_per_day if avg_bikes_per_day > 0 else data['min']
            
            # Set zorder to ensure fill is behind the average line.
            ax1.fill_between(x, min_per_bike, max_per_bike, color=colors[i], alpha=0.15, label=f'Range - {labels[i]}', zorder=2)
            # Increased linewidth for thicker average line and set zorder to be on top.
            ax1.plot(x, avg_per_bike, color=colors[i], linewidth=2.5, label=f'Average - {labels[i]}', zorder=3)

        ax1.set_xlim(0, 1439)
        ax1.set_ylim(0, 1.6) 
        ax1.set_ylabel('Grid Load (kW/bike)')
        ax1.grid(True, which='major', axis='y', linestyle='--', alpha=0.7)
        ax1.axhline(0, color='black', linewidth=0.75, linestyle='-')

        ax2 = ax1.twinx()
        ax2.set_ylabel('Total Fleet Grid Load (kW)')
        y1_min, y1_max = ax1.get_ylim()
        ax2.set_ylim(y1_min * avg_bikes_per_day, y1_max * avg_bikes_per_day)

        ax1.set_xticks(ticks=range(0, 24 * 60, 120), labels=[f'{h:02d}:00' for h in range(0, 24, 2)])
        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

        handles, legend_labels = ax1.get_legend_handles_labels()
        order = sorted(range(len(legend_labels)), key=lambda k: 'Tariff' in legend_labels[k])
        ax1.legend([handles[idx] for idx in order], [legend_labels[idx] for idx in order], loc='upper left', framealpha=0.9)
        
        solar_per_bike_val = scale / avg_bikes_per_day if avg_bikes_per_day > 0 else scale
        info_text = (
            f'Avg. Daily Active Bikes: {avg_bikes_per_day:.2f}\n'
            f'Total Fleet Size: {fleet_size} Bikes\n'
            f'Avg. Daily Energy Use: {energy_per_bike:.2f} kWh/bike'
            # f'Solar Capacity: {solar_per_bike_val:.2f} kWp/bike'
        )
        
        ax1.text(0.5, 0.98, info_text, 
                 transform=ax1.transAxes,
                 ha='center', va='top', fontsize=14,
                 bbox=dict(boxstyle='round', facecolor='white', edgecolor='black', alpha=0.8))

        plt.tight_layout()
        
        try:
            plt.savefig(save_path, dpi=300)
            print(f"\n✅ Plot saved to: {save_path}")
        except Exception as e:
            print(f"❌ Error saving plot: {e}")
            
        plt.close()

    # --- Generate the three separate plots ---
    save_path_12 = f"{base_save_name}_approaches_1_2.png"
    create_plot([1, 2], save_path_12)

    save_path_34 = f"{base_save_name}_approaches_3_4.png"
    create_plot([3, 4], save_path_34)
    
    save_path_all = f"{base_save_name}_all_approaches.png"
    create_plot([1, 2, 3, 4], save_path_all)


# --- Script Execution ---

if __name__ == "__main__":
    # Define file paths
    TRIP_DATA_FILE = 'trips_random_allocation.csv'
    CHARGING_LOAD_FILE = '../battery_charging_logs/charging_load_per_minute.csv'
    SOLAR_DATA_FILE = '../cpt_solar_data/1kWdc/average_power_1min.csv'
    
    # Check if all required files exist
    if not all(os.path.exists(f) for f in [TRIP_DATA_FILE, CHARGING_LOAD_FILE, SOLAR_DATA_FILE]):
        print("❌ Error: One or more required data files not found. Please ensure the following files exist:")
        print(f"  - {TRIP_DATA_FILE}")
        print(f"  - {CHARGING_LOAD_FILE}")
        print(f"  - {SOLAR_DATA_FILE}")
    else:
        print(f"Calculating fleet stats from: {TRIP_DATA_FILE}")
        avg_bikes, energy_per_bike, fleet_size = calculate_fleet_stats(TRIP_DATA_FILE)
        
        if avg_bikes is not None:
            print("--- Fleet Statistics Summary ---")
            print(f"Average Bikes per Day: {avg_bikes:.2f}")
            print(f"Total Fleet Size: {fleet_size} bikes")
            print(f"Energy per Bike per Day: {energy_per_bike:.2f} kWh\n")

            print(f"Loading charging data from: {CHARGING_LOAD_FILE}")
            df_charge = pd.read_csv(CHARGING_LOAD_FILE)
            
            print(f"Loading solar data from: {SOLAR_DATA_FILE}")
            df_solar = pd.read_csv(SOLAR_DATA_FILE)
            
            base_name_no_ext = os.path.splitext(os.path.basename(CHARGING_LOAD_FILE))[0]
            
            process_and_generate_plots(df_charge, df_solar, base_name_no_ext, avg_bikes, energy_per_bike, fleet_size)
        else:
            print("Could not calculate fleet statistics. Aborting plot generation.")
