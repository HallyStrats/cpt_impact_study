import pandas as pd
import numpy as np
import os
import argparse
from collections import deque
import math
import logging

# --- Setup for logging errors ---
logging.basicConfig(
    filename='simulation_errors.log',
    level=logging.ERROR,
    filemode='w',  # Overwrite log file on each run
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# --- Main Processing Function ---

def process_swap_log(swap_log_path, output_path, profile_path, solar_profile_path, singular_battery_range_km, add_day_type=False, max_buffer_app3=999, max_buffer_app4=999):
    """
    Processes a battery swap log to model the grid load from charging.
    """
    # --- File Loading ---
    try:
        profile = pd.read_csv(profile_path)
        swap_log = pd.read_csv(swap_log_path)
        solar_profile_1kw = pd.read_csv(solar_profile_path)
    except FileNotFoundError as e:
        print(f"Error: Input file not found. {e}")
        logging.error(f"Input file not found: {e}")
        return

    if swap_log.empty:
        print("Warning: Swap log is empty. All model outputs will be zero.")
     
    # --- Data Preparation ---
    print("Preparing data and calculating date ranges...")
    if not swap_log.empty:
        swap_log['swap_datetime'] = pd.to_datetime(swap_log['date'] + ' ' + swap_log['start_time']).dt.round('min')
     
    for i in [1, 2, 3, 4]:
        swap_log[f'soc_rr_app_{i}'] = np.nan

    start_range = swap_log['swap_datetime'].min().floor('D') if not swap_log.empty else pd.Timestamp.now().floor('D')
    max_charge_duration = pd.Timedelta(minutes=len(profile))
    end_range = (swap_log['swap_datetime'].max() if not swap_log.empty else pd.Timestamp.now()) + max_charge_duration
    minutes = pd.date_range(start=start_range, end=end_range, freq='min')
    df = pd.DataFrame(index=minutes)
     
    total_days = max(len(swap_log['swap_datetime'].dt.normalize().unique()), 1) if not swap_log.empty else 1
     
    # --- Pre-computation ---
    profile['soc_rounded'] = profile['soc'].round(0)
    profile['energy_to_full_kwh'] = (profile['grid_load'].iloc[::-1].cumsum().iloc[::-1]) / 60
    soc_map = profile.drop_duplicates('soc_rounded').set_index('soc_rounded')
    soc_to_offset_map = soc_map['soc'].index.searchsorted(range(101))
    soc_to_energy_map = soc_map['energy_to_full_kwh']

    # --- Prepare Swap vs. Home Charge Data ---
    print("Preparing swap and home charge data for all approaches...")
    for i in [1, 2, 3, 4]:
        df[f'batteries_home_charged_app_{i}'] = 0
        df[f'batteries_swapped_out_app_{i}'] = 0

    # --- Data for App 1, 3 ---
    app1_swaps = swap_log[swap_log['battery_swap_rr_app_1'] == 1].copy()
    if not app1_swaps.empty:
        app1_swaps['soc'] = (app1_swaps['swapped_remaining_range_rr_app_1'] / singular_battery_range_km) * 100
        swap_log.loc[app1_swaps.index, 'soc_rr_app_1'] = app1_swaps['soc']
        swap_log.loc[app1_swaps.index, 'soc_rr_app_3'] = app1_swaps['soc']

    swaps_demand_at_minute_app1 = app1_swaps.groupby('swap_datetime').size() if not app1_swaps.empty else pd.Series(dtype=int)
    swapped_out_series_app1 = df.index.to_series().map(swaps_demand_at_minute_app1).fillna(0).astype(int)
     
    df['batteries_swapped_out_app_1'] = swapped_out_series_app1
    df['batteries_swapped_out_app_3'] = swapped_out_series_app1
    swaps_out_soc_at_minute_app1 = app1_swaps.set_index('swap_datetime')['soc'] if not app1_swaps.empty else pd.Series(dtype=float)

    # --- Prepare dedicated data for App 2 and 4 ---
    app2_events = swap_log[swap_log['battery_swap_rr_app_2'] > 0].copy()
    if not app2_events.empty:
        app2_events['soc'] = (app2_events['swapped_remaining_range_rr_app_2'] / singular_battery_range_km) * 100
        swap_log.loc[app2_events.index, 'soc_rr_app_2'] = app2_events['soc']
        swap_log.loc[app2_events.index, 'soc_rr_app_4'] = app2_events['soc']

        app2_station_swaps = app2_events[app2_events['swap_type'] == 1]
        swaps_demand_at_minute_app2 = app2_station_swaps.groupby('swap_datetime').size()
        df['batteries_swapped_out_app_2'] = df.index.to_series().map(swaps_demand_at_minute_app2).fillna(0).astype(int)

        app2_home_charges = app2_events[app2_events['swap_type'] == 2]
        home_charge_demand_at_minute_app2 = app2_home_charges.groupby('swap_datetime').size()
        df['batteries_home_charged_app_2'] = df.index.to_series().map(home_charge_demand_at_minute_app2).fillna(0).astype(int)
         
        app4_total_demand = app2_events.groupby('swap_datetime').size()
        df['batteries_swapped_out_app_4'] = df.index.to_series().map(app4_total_demand).fillna(0).astype(int)
        swaps_out_soc_at_minute_app2_4 = app2_events.set_index('swap_datetime')['soc'] if not app2_events.empty else pd.Series(dtype=float)

    fleet_size = swap_log['bike_id'].nunique() if not swap_log.empty else 0
    
    # --- Process Approaches 1 & 2 (Unmanaged, Swap-driven Charging) ---
    print("Processing Approaches 1 & 2 (Unmanaged)...")
    energy_app1_total_kwh = 0
    if not swap_log.empty:
        for approach in [1, 2]:
            # This section remains unchanged and calculates the optimal buffer for unmanaged charging
            swapping_grid_load_series = pd.Series(0.0, index=minutes)
            home_grid_load_series = pd.Series(0.0, index=minutes)
            swapping_on_charge_series = pd.Series(0, index=minutes, dtype=int)
            home_on_charge_series = pd.Series(0, index=minutes, dtype=int)
            station_swap_completions_series = pd.Series(0, index=minutes, dtype=int)

            all_charging_events = swap_log[swap_log[f'battery_swap_rr_app_{approach}'] > 0].copy()

            if approach == 1:
                station_swaps = all_charging_events
                home_charges = pd.DataFrame()
            else:
                station_swaps = all_charging_events[all_charging_events['swap_type'] == 1]
                home_charges = all_charging_events[all_charging_events['swap_type'] == 2]

            for idx, row in station_swaps.iterrows():
                initial_range = row[f'swapped_remaining_range_rr_app_{approach}']
                if pd.isna(initial_range) or initial_range < 0: continue
                initial_soc = (initial_range / singular_battery_range_km) * 100
                if not (0 <= initial_soc <= 100): continue
                swap_log.at[idx, f'soc_rr_app_{approach}'] = initial_soc
                idx_start = soc_to_offset_map[int(round(initial_soc))]
                if (charging_duration_minutes := len(profile) - idx_start) > 0:
                    grid_load_values = profile['grid_load'].iloc[idx_start:].values
                    charge_times = pd.date_range(start=row['swap_datetime'], periods=charging_duration_minutes, freq='min')
                    valid_times = swapping_grid_load_series.index.intersection(charge_times)
                    swapping_grid_load_series.loc[valid_times] += pd.Series(grid_load_values[:len(valid_times)], index=valid_times)
                    swapping_on_charge_series.loc[valid_times] += 1
                    end_charge_time = charge_times.max()
                    if end_charge_time in station_swap_completions_series.index:
                        station_swap_completions_series.loc[end_charge_time] += 1
             
            for idx, row in home_charges.iterrows():
                initial_range = row[f'swapped_remaining_range_rr_app_{approach}']
                if pd.isna(initial_range) or initial_range < 0: continue
                initial_soc = (initial_range / singular_battery_range_km) * 100
                if not (0 <= initial_soc <= 100): continue
                swap_log.at[idx, f'soc_rr_app_{approach}'] = initial_soc
                idx_start = soc_to_offset_map[int(round(initial_soc))]
                if (charging_duration_minutes := len(profile) - idx_start) > 0:
                    grid_load_values = profile['grid_load'].iloc[idx_start:].values
                    charge_times = pd.date_range(start=row['swap_datetime'], periods=charging_duration_minutes, freq='min')
                    valid_times = home_grid_load_series.index.intersection(charge_times)
                    home_grid_load_series.loc[valid_times] += pd.Series(grid_load_values[:len(valid_times)], index=valid_times)
                    home_on_charge_series.loc[valid_times] += 1

            df[f'grid_load_app_{approach}'] = (swapping_grid_load_series + home_grid_load_series).fillna(0)
            df[f'swapping_batteries_on_charge_app_{approach}'] = swapping_on_charge_series.fillna(0)
            df[f'home_batteries_on_charge_app_{approach}'] = home_on_charge_series.fillna(0)
             
            cumulative_completions = station_swap_completions_series.cumsum()
            cumulative_station_swaps = df[f'batteries_swapped_out_app_{approach}'].cumsum()
            net_flow = cumulative_station_swaps - cumulative_completions
            required_buffer = net_flow.max()
            print(f"App {approach}: Calculated an optimal buffer of {required_buffer} spare batteries.")

            fully_charged_raw = required_buffer + cumulative_completions - cumulative_station_swaps
            df[f'fully_charged_waiting_app_{approach}'] = fully_charged_raw.clip(lower=0)
            
            if approach == 1:
                energy_app1_total_kwh = df[f'grid_load_app_{approach}'].sum() / 60
    else:
        for approach in [1, 2]:
            df[f'grid_load_app_{approach}'] = 0.0
            df[f'swapping_batteries_on_charge_app_{approach}'] = 0
            df[f'home_batteries_on_charge_app_{approach}'] = 0
            df[f'fully_charged_waiting_app_{approach}'] = 0

    # --- Run Approach 3 Simulation (Solar Following with Off-Peak Balancing) ---
    print(f"\n--- Running Approach 3: Solar Following (Max Buffer: {max_buffer_app3}) ---")
    
    solar_profile_1kw['time'] = pd.to_datetime(solar_profile_1kw['Time'], format='%H:%M').dt.time
    solar_power_1kw_by_time = solar_profile_1kw.set_index('time')['Average_Power_kW']
    shifted_solar_values = np.roll(solar_power_1kw_by_time.values, 120); shifted_solar_values[:120] = 0
    solar_power_1kw_by_time = pd.Series(shifted_solar_values, index=solar_power_1kw_by_time.index)
    daily_energy_demand_kwh = (energy_app1_total_kwh / total_days) if energy_app1_total_kwh > 0 else (solar_power_1kw_by_time.sum() / 60)
    scale_factor = 160
    scaled_solar_profile = solar_power_1kw_by_time * scale_factor
    print(f"Target daily energy for scaling: {daily_energy_demand_kwh:.2f} kWh; Solar system scaled to {scale_factor} kWdc.")
     
    depleted_pool_app3, paused_pool_app3, charging_slots_app3 = deque(), deque(), []
    storage_pool_app3 = deque([{'offset': 0} for _ in range(200)])
     
    fully_charged_pool_count_app3 = 0
    station_buffer_size_app3 = 0
    off_peak_target_power_app3 = 0
    grid_load_results_app3, on_charge_results_app3, fully_charged_results_app3 = [], [], []

    for timestamp in df.index:
        demand_count = df['batteries_swapped_out_app_3'].get(timestamp, 0)
        if demand_count > 0:
            if demand_count > fully_charged_pool_count_app3:
                 batteries_needed = demand_count - fully_charged_pool_count_app3
                 can_spawn = max(0, max_buffer_app3 - station_buffer_size_app3)
                 batteries_to_spawn = min(batteries_needed, can_spawn)
                 
                 if batteries_to_spawn > 0:
                     station_buffer_size_app3 += batteries_to_spawn
                     fully_charged_pool_count_app3 += batteries_to_spawn
            
            fulfilled_demand = min(demand_count, fully_charged_pool_count_app3)
            if fulfilled_demand < demand_count:
                unfulfilled = demand_count - fulfilled_demand
                logging.error(f"App 3 STOCKOUT at {timestamp}: Demand={demand_count}, Available={fulfilled_demand}, Unfulfilled={unfulfilled}")
            
            fully_charged_pool_count_app3 -= fulfilled_demand
            all_swapped_socs = swaps_out_soc_at_minute_app1.loc[[timestamp]].tolist()
            for soc in all_swapped_socs[:fulfilled_demand]:
                 if 0 <= soc < 100: depleted_pool_app3.append(soc)

        next_charging_slots = []
        for slot in charging_slots_app3:
            slot['offset'] += 1
            if slot['offset'] >= len(profile):
                if slot.get('is_storage_battery'):
                    storage_pool_app3.append({'offset': 0})
                else:
                    fully_charged_pool_count_app3 += 1
            else:
                next_charging_slots.append(slot)
        charging_slots_app3 = next_charging_slots

        # --- OFF-PEAK CHARGING DISABLED ---
        # if timestamp.time() == pd.to_datetime('22:00').time():
        #     off_peak_duration_hours = 8
        #     energy_to_charge_kwh = sum(soc_to_energy_map.loc[int(round(soc))] for soc in depleted_pool_app3)
        #     energy_from_paused_fleet_batteries = sum(
        #         profile['energy_to_full_kwh'].iloc[slot['offset']]
        #         for slot in paused_pool_app3 if not slot.get('is_storage_battery')
        #     )
        #     energy_to_charge_kwh += energy_from_paused_fleet_batteries
        #     if energy_to_charge_kwh > 0:
        #         off_peak_target_power_app3 = energy_to_charge_kwh / off_peak_duration_hours
        #     else:
        #         off_peak_target_power_app3 = 0

        is_off_peak = (timestamp.hour >= 22 or timestamp.hour < 4)
        current_minute_load = sum(profile['grid_load'].iloc[slot['offset']] for slot in charging_slots_app3)

        # --- OFF-PEAK CHARGING DISABLED ---
        # if is_off_peak:
        #     next_paused_pool = deque()
        #     for _ in range(len(paused_pool_app3)):
        #         paused_battery = paused_pool_app3.popleft()
        #         if not paused_battery.get('is_storage_battery'):
        #             charging_slots_app3.append(paused_battery)
        #             current_minute_load += profile['grid_load'].iloc[paused_battery['offset']]
        #         else:
        #             next_paused_pool.append(paused_battery)
        #     paused_pool_app3 = next_paused_pool
        #     while current_minute_load < off_peak_target_power_app3 and depleted_pool_app3:
        #         soc = depleted_pool_app3.popleft()
        #         new_battery = {'offset': soc_to_offset_map[int(round(soc))]}
        #         charging_slots_app3.append(new_battery)
        #         current_minute_load += profile['grid_load'].iloc[new_battery['offset']]
        # else:
        
        # The original 'else' logic now runs all the time.
        solar_is_active = (timestamp.hour >= 6 and timestamp.hour < 18)
        if solar_is_active:
            if timestamp.time() == pd.to_datetime('06:00').time():
                 off_peak_target_power_app3 = 0
            solar_target_kw = scaled_solar_profile.get(timestamp.time(), 0)
            while current_minute_load - solar_target_kw > 1 and charging_slots_app3:
                idx_to_pause = max(range(len(charging_slots_app3)), key=lambda i: charging_slots_app3[i]['offset'])
                paused_battery = charging_slots_app3.pop(idx_to_pause)
                paused_pool_app3.append(paused_battery)
                current_minute_load -= profile['grid_load'].iloc[paused_battery['offset']]
            while solar_target_kw - current_minute_load >= 1:
                new_battery = None
                if paused_pool_app3:
                    new_battery = paused_pool_app3.popleft()
                elif depleted_pool_app3:
                    soc = depleted_pool_app3.popleft()
                    new_battery = {'offset': soc_to_offset_map[int(round(soc))]}
                elif storage_pool_app3:
                    new_battery = storage_pool_app3.popleft()
                    new_battery['is_storage_battery'] = True
                else: break
                charging_slots_app3.append(new_battery)
                current_minute_load += profile['grid_load'].iloc[new_battery['offset']]
         
        final_load = sum(profile['grid_load'].iloc[slot['offset']] for slot in charging_slots_app3)
        grid_load_results_app3.append(final_load)
        on_charge_results_app3.append(len(charging_slots_app3))
        fully_charged_results_app3.append(fully_charged_pool_count_app3)
    
    print(f"App 3: Final buffer size reached: {station_buffer_size_app3} (Max was {max_buffer_app3}).")
    df['grid_load_app_3'] = grid_load_results_app3
    df['swapping_batteries_on_charge_app_3'] = on_charge_results_app3
    df['home_batteries_on_charge_app_3'] = 0
    df['fully_charged_waiting_app_3'] = fully_charged_results_app3

    # --- Run Approach 4 Simulation (Off-Peak Load Balancing) ---
    print(f"\n--- Running Approach 4: Off-Peak Load Balancing (Max Buffer: {max_buffer_app4}) ---")
    depleted_pool_app4, charging_slots_app4 = deque(), []
    
    fully_charged_pool_count_app4 = 0
    station_buffer_size_app4 = 0
    energy_needed_kwh_app4, target_power_app4 = 0, 0
    grid_load_results_app4, on_charge_results_app4, fully_charged_results_app4 = [], [], []

    for timestamp in df.index:
        demand_count = df['batteries_swapped_out_app_4'].get(timestamp, 0)
        if demand_count > 0:
            if demand_count > fully_charged_pool_count_app4:
                batteries_needed = demand_count - fully_charged_pool_count_app4
                can_spawn = max(0, max_buffer_app4 - station_buffer_size_app4)
                batteries_to_spawn = min(batteries_needed, can_spawn)
                
                if batteries_to_spawn > 0:
                    station_buffer_size_app4 += batteries_to_spawn
                    fully_charged_pool_count_app4 += batteries_to_spawn

            fulfilled_demand = min(demand_count, fully_charged_pool_count_app4)
            if fulfilled_demand < demand_count:
                unfulfilled = demand_count - fulfilled_demand
                logging.error(f"App 4 STOCKOUT at {timestamp}: Demand={demand_count}, Available={fulfilled_demand}, Unfulfilled={unfulfilled}")

            fully_charged_pool_count_app4 -= fulfilled_demand
            all_swapped_socs = swaps_out_soc_at_minute_app2_4.loc[[timestamp]].tolist()
            for soc in all_swapped_socs[:fulfilled_demand]:
                if 0 <= soc < 100:
                    depleted_pool_app4.append(soc)
                    energy_needed_kwh_app4 += soc_to_energy_map.loc[int(round(soc))]

        next_charging_slots = []
        current_minute_load = 0
        for slot in charging_slots_app4:
            slot['offset'] += 1
            if slot['offset'] >= len(profile):
                fully_charged_pool_count_app4 += 1
            else:
                current_minute_load += profile['grid_load'].iloc[slot['offset']]
                next_charging_slots.append(slot)
        charging_slots_app4 = next_charging_slots

        if timestamp.time() == pd.to_datetime('22:00').time():
            off_peak_duration_hours = 6
            if energy_needed_kwh_app4 > 0:
                target_power_app4 = energy_needed_kwh_app4 / off_peak_duration_hours
            else:
                target_power_app4 = 0
            energy_needed_kwh_app4 = 0

        is_off_peak = (timestamp.hour >= 22 or timestamp.hour < 4)
        if is_off_peak and target_power_app4 > 0:
            while current_minute_load < target_power_app4 and depleted_pool_app4:
                soc = depleted_pool_app4.popleft()
                new_battery = {'offset': soc_to_offset_map[int(round(soc))]}
                charging_slots_app4.append(new_battery)
                current_minute_load += profile['grid_load'].iloc[new_battery['offset']]
        
        # --- NEW: Proactive Charging Logic for Approach 4 ---
        # If outside off-peak hours and spare batteries are very low, start charging
        # one battery immediately to prevent imminent stockouts. This makes the system adaptive.
        else:
            emergency_threshold = 5  # Start charging if spares drop below this number
            if fully_charged_pool_count_app4 < emergency_threshold and depleted_pool_app4:
                # To prevent constant charging of single batteries, only start one if none are already charging
                if len(charging_slots_app4) == 0:
                    soc = depleted_pool_app4.popleft()
                    new_battery = {'offset': soc_to_offset_map[int(round(soc))]}
                    charging_slots_app4.append(new_battery)
        # --- END NEW LOGIC ---

        final_load = sum(profile['grid_load'].iloc[slot['offset']] for slot in charging_slots_app4)
        grid_load_results_app4.append(final_load)
        on_charge_results_app4.append(len(charging_slots_app4))
        fully_charged_results_app4.append(fully_charged_pool_count_app4)
        
    print(f"App 4: Final buffer size reached: {station_buffer_size_app4} (Max was {max_buffer_app4}).")
    df['grid_load_app_4'] = grid_load_results_app4
    df['swapping_batteries_on_charge_app_4'] = on_charge_results_app4
    df['home_batteries_on_charge_app_4'] = 0
    df['fully_charged_waiting_app_4'] = fully_charged_results_app4

    # --- Calculate final resource tracking columns ---
    print("\nCalculating final resource counts...")
    for i in range(1, 5):
        df[f'chargers_in_use_app_{i}'] = (
            df.get(f'swapping_batteries_on_charge_app_{i}', 0) +
            df.get(f'home_batteries_on_charge_app_{i}', 0)
        )
        df[f'total_batteries_in_system_app_{i}'] = (
            df.get(f'swapping_batteries_on_charge_app_{i}', 0) +
            df.get(f'fully_charged_waiting_app_{i}', 0) +
            (fleet_size - df.get(f'home_batteries_on_charge_app_{i}', 0))
        )

    # --- Finalize and Save ---
    print("\nSimulation complete. Saving results...")
    output_dir = os.path.dirname(output_path)
    if not swap_log.empty:
        output_swap_log_path = os.path.join(output_dir, os.path.basename(swap_log_path).replace('.csv', '_with_soc.csv'))
        swap_log.to_csv(output_swap_log_path, index=False)
        print(f"Updated swap log with SOC saved to {output_swap_log_path}")
     
    if add_day_type:
        df['day_type'] = df.index.map(lambda x: 'saturday' if x.weekday() == 5 else 'sunday' if x.weekday() == 6 else 'weekday')
     
    df.to_csv(output_path)
    print(f"✅ Charging load dataset saved to {output_path}")

# --- Main execution block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process battery swap logs to model charging grid load.")
    parser.add_argument('--profile', type=str, required=True, help='(Required) Path to the charging profile CSV file.')
    parser.add_argument('--range', type=float, default=60.0, dest='battery_range', help='Range of a single battery in km. Default: 60.0')
    parser.add_argument('--input_dir', type=str, default='../battery_swap_logs', help='Directory for input swap logs. Default: ../battery_swap_logs')
    parser.add_argument('--output_dir', type=str, default='../battery_charging_logs', help='Directory for output charging logs. Default: ../battery_charging_logs')
    parser.add_argument('--solar_profile', type=str, default='../cpt_solar_data/1kWdc/average_power_1min.csv', help='(App 3) Path to the 1-min solar profile CSV.')
    parser.add_argument('--max_buffer_app3', type=int, default=999, help='(App 3) Maximum size of the spare battery buffer. Default: 999 (unlimited)')
    parser.add_argument('--max_buffer_app4', type=int, default=999, help='(App 4) Maximum size of the spare battery buffer. Default: 999 (unlimited)')
     
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    combined_swap_log_path = os.path.join(args.input_dir, 'battery_swap_log.csv')
    combined_output_file = os.path.join(args.output_dir, 'charging_load_per_minute.csv')

    if os.path.exists(combined_swap_log_path):
        print(f"Processing combined swap log: {combined_swap_log_path}")
        process_swap_log(
            swap_log_path=combined_swap_log_path, 
            output_path=combined_output_file, 
            profile_path=args.profile,
            solar_profile_path=args.solar_profile,
            singular_battery_range_km=args.battery_range,
            add_day_type=True,
            max_buffer_app3=args.max_buffer_app3,
            max_buffer_app4=args.max_buffer_app4
        )
    else:
        print(f"Error: Swap log not now found at {combined_swap_log_path}. Please ensure the file exists.")