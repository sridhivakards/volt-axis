-- Load the cleaned NASA battery table into MySQL (then connect Power BI to it)
CREATE DATABASE IF NOT EXISTS ev_battery;
USE ev_battery;

CREATE TABLE IF NOT EXISTS discharge_cycles (
  battery_id VARCHAR(8),
  cycle INT,
  capacity_ah DOUBLE,
  discharge_time_s DOUBLE,
  mean_voltage DOUBLE,
  min_voltage DOUBLE,
  max_temp_c DOUBLE,
  mean_temp_c DOUBLE,
  soh_pct DOUBLE,
  resid DOUBLE,
  anomaly TINYINT,
  rul DOUBLE,
  capacity_ah_sm DOUBLE,
  discharge_time_s_sm DOUBLE,
  mean_voltage_sm DOUBLE,
  max_temp_c_sm DOUBLE,
  cap_slope DOUBLE,
  soh_pred DOUBLE,
  rul_pred DOUBLE,
  PRIMARY KEY (battery_id, cycle)
);

-- Change the path to where you saved battery_cleaned.csv
LOAD DATA LOCAL INFILE 'battery_cleaned.csv' INTO TABLE discharge_cycles
FIELDS TERMINATED BY ','
IGNORE 1 LINES
(battery_id, cycle, capacity_ah, discharge_time_s, mean_voltage, min_voltage, max_temp_c, mean_temp_c,
 soh_pct, resid, anomaly, @rul, capacity_ah_sm, discharge_time_s_sm, mean_voltage_sm, max_temp_c_sm, cap_slope, soh_pred, @rp)
SET rul = NULLIF(@rul, ''), rul_pred = NULLIF(@rp, '');
