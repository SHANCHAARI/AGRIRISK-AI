-- AgriRisk AI - Supabase Schema
-- Run this in your Supabase SQL Editor

-- Enable Row Level Security
-- Create profiles table (extends auth.users)
CREATE TABLE IF NOT EXISTS profiles (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    role TEXT NOT NULL DEFAULT 'farmer' CHECK (role IN ('farmer', 'bank_officer', 'admin')),
    full_name TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create farmer_profiles table
CREATE TABLE IF NOT EXISTS farmer_profiles (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    village TEXT,
    state TEXT,
    land_size NUMERIC(10,2) DEFAULT 1,
    crop_type TEXT DEFAULT 'rice',
    irrigation_type TEXT DEFAULT 'rainfed',
    past_yields JSONB DEFAULT '[]'::jsonb,
    previous_loan NUMERIC(12,2) DEFAULT 0,
    repayment_status TEXT DEFAULT 'none',
    insurance_enrolled BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(user_id)
);

-- Create predictions table
CREATE TABLE IF NOT EXISTS predictions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    farmer_id UUID NOT NULL REFERENCES farmer_profiles(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    -- Input params
    rainfall_deviation NUMERIC(8,2) DEFAULT 0,
    temperature_anomaly NUMERIC(8,2) DEFAULT 0,
    market_price NUMERIC(12,2) DEFAULT 0,
    threshold_yield NUMERIC(10,2),
    sum_insured NUMERIC(12,2),
    -- Results
    predicted_yield NUMERIC(10,2),
    predicted_income NUMERIC(14,2),
    gross_income NUMERIC(14,2),
    weather_risk_score INTEGER,
    weather_risk_level TEXT,
    health_score INTEGER,
    health_grade TEXT,
    safe_loan_amount NUMERIC(14,2),
    default_probability NUMERIC(6,4),
    insurance_eligible BOOLEAN DEFAULT FALSE,
    claim_amount NUMERIC(14,2) DEFAULT 0,
    -- Full results JSON
    full_result JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- ===== ROW LEVEL SECURITY =====

ALTER TABLE profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE farmer_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE predictions ENABLE ROW LEVEL SECURITY;

-- Profiles: users can read own profile, admins can read all
CREATE POLICY "Users can view own profile" ON profiles
    FOR SELECT USING (auth.uid() = id);

CREATE POLICY "Users can update own profile" ON profiles
    FOR UPDATE USING (auth.uid() = id);

CREATE POLICY "Users can insert own profile" ON profiles
    FOR INSERT WITH CHECK (auth.uid() = id);

-- Farmer profiles: farmers see own, bank officers and admins see all
CREATE POLICY "Farmers can manage own profile" ON farmer_profiles
    FOR ALL USING (auth.uid() = user_id);

CREATE POLICY "Bank officers can view all farmers" ON farmer_profiles
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM profiles WHERE id = auth.uid() AND role IN ('bank_officer', 'admin'))
    );

-- Predictions: farmers see own, bank/admin see all
CREATE POLICY "Farmers can manage own predictions" ON predictions
    FOR ALL USING (auth.uid() = user_id);

CREATE POLICY "Bank officers can view all predictions" ON predictions
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM profiles WHERE id = auth.uid() AND role IN ('bank_officer', 'admin'))
    );

-- ===== TRIGGER: auto-create profile on signup =====
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER AS $$
BEGIN
    INSERT INTO public.profiles (id, role, full_name)
    VALUES (
        NEW.id,
        COALESCE(NEW.raw_user_meta_data->>'role', 'farmer'),
        COALESCE(NEW.raw_user_meta_data->>'full_name', '')
    );
    RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

CREATE OR REPLACE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

-- ===== INDEXES =====
CREATE INDEX IF NOT EXISTS idx_farmer_profiles_user_id ON farmer_profiles(user_id);
CREATE INDEX IF NOT EXISTS idx_predictions_farmer_id ON predictions(farmer_id);
CREATE INDEX IF NOT EXISTS idx_predictions_user_id ON predictions(user_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at DESC);
