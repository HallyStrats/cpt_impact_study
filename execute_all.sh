#!/bin/bash

# --- CONFIGURATION ---
# Define the maximum number of spare batteries (the buffer) for the managed approaches.
# This number is in addition to the batteries currently on the bikes.
MAX_BUFFER_APP3=9999
MAX_BUFFER_APP4=9999

# Define the battery ranges you want to test
RANGES=(75)
# --- END CONFIGURATION ---


# Main loop to run the simulation for each range
for r in "${RANGES[@]}"; do
  echo "=================================================="
  echo "RUNNING SIMULATION FOR BATTERY RANGE: $r km"
  echo "With Max Buffer App3: $MAX_BUFFER_APP3, App4: $MAX_BUFFER_APP4"
  echo "=================================================="

  # Run the simulation pipeline
  # The --range argument and new buffer limits are passed to each script that needs them.
  python3 split_datasets.py
  python3 append_remaining_range.py --range "$r"
  python3 make_battery_swap_log.py
  # --- CHANGE: Added the new arguments for max buffer sizes ---
  python3 make_battery_charging_queue.py \
    --range "$r" \
    --profile ../charging_profiles/3.24kWh_charger_0.5C_adjusted.csv \
    --max_buffer_app3 "$MAX_BUFFER_APP3" \
    --max_buffer_app4 "$MAX_BUFFER_APP4"
  
  python3 plot_energy_solar_no_effective_load.py
  
  # New final step to collect results for this run
  python3 collect_data.py --range "$r"
  
  # Clean up intermediate files for the next run
  # bash clean.sh

  echo "COMPLETED RUN FOR RANGE: $r km"
  echo ""
done

echo "All simulation runs are complete. Results are in results.csv"