# Function 4: Hourly Turning Movement Estimation (No U-Turns)

## Purpose
Estimate hourly traffic volumes for 12 turning movements at three Lincoln intersections using daily traffic volumes.

## Methodology
- Excludes all U-turn movements.
- Aggregates 15-minute traffic counts into hourly volumes.
- Uses pooled movement percentages from previous valid days.
- Tests calibration windows from 1 to 90 days.
- Uses chronological validation: only earlier days are used to estimate each test day.
- Evaluates accuracy using Weighted Absolute Percentage Error (WAPE).

## Outputs
- `hourly_turning_wape_by_days.csv`: Overall WAPE by calibration window.
- `hourly_turning_wape_by_movement.csv`: WAPE for each movement.
- `hourly_turning_estimates_vs_actual.csv.gz`: Estimated and actual hourly volumes.
- `pooled_hourly_movement_percentages.csv`: Pooled hourly movement percentages.
- `minimum_days_for_error_thresholds.csv`: Calibration days required to reach error targets.
- `hourly_turning_data_quality.csv`: Data quality summary.
- `figures/wape_by_calibration_days.png`: Overall estimation error by calibration window.

## Intersections
- 40th Street & Normal Boulevard
- 40th Street & South Street
- South Street & Normal Boulevard
