-- Supabase (PostgreSQL) schema for VoltAxis Motors NASA & Custom Battery Cycles
-- Run this in Supabase Dashboard -> SQL Editor

CREATE TABLE IF NOT EXISTS public.discharge_cycles (
  id BIGSERIAL PRIMARY KEY,
  battery_id TEXT NOT NULL,
  cycle INTEGER NOT NULL,
  capacity_ah DOUBLE PRECISION NOT NULL,
  discharge_time_s DOUBLE PRECISION,
  mean_voltage DOUBLE PRECISION,
  min_voltage DOUBLE PRECISION,
  max_temp_c DOUBLE PRECISION,
  mean_temp_c DOUBLE PRECISION,
  soh_pct DOUBLE PRECISION,
  resid DOUBLE PRECISION,
  anomaly SMALLINT DEFAULT 0,
  rul DOUBLE PRECISION,
  capacity_ah_sm DOUBLE PRECISION,
  discharge_time_s_sm DOUBLE PRECISION,
  mean_voltage_sm DOUBLE PRECISION,
  max_temp_c_sm DOUBLE PRECISION,
  cap_slope DOUBLE PRECISION,
  soh_pred DOUBLE PRECISION,
  rul_pred DOUBLE PRECISION,
  created_at TIMESTAMPTZ DEFAULT NOW(),
  UNIQUE (battery_id, cycle)
);

-- Enable Row Level Security (RLS)
ALTER TABLE public.discharge_cycles ENABLE ROW LEVEL SECURITY;

-- Allow public read access for the portfolio dashboard
CREATE POLICY "Allow public read access"
  ON public.discharge_cycles
  FOR SELECT
  TO anon, authenticated
  USING (true);

-- Allow authenticated users to insert/update recorded battery cycles
CREATE POLICY "Allow authenticated inserts"
  ON public.discharge_cycles
  FOR INSERT
  TO authenticated
  WITH CHECK (true);
