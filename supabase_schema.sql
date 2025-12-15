-- Supabase Database Schema for Resume Optimizer
-- Execute this SQL in your Supabase SQL Editor

-- Create the analyses table
CREATE TABLE analyses (
    id UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_id TEXT NOT NULL,
    job_title TEXT NOT NULL,
    ats_score REAL,
    insights JSONB,
    optimized_resume TEXT,
    cover_letter TEXT,
    resume_file_url TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create an index on user_id for faster queries
CREATE INDEX idx_analyses_user_id ON analyses(user_id);

-- Create an index on created_at for sorting
CREATE INDEX idx_analyses_created_at ON analyses(created_at);

-- Enable Row Level Security (RLS)
ALTER TABLE analyses ENABLE ROW LEVEL SECURITY;

-- Create a policy that allows users to read their own analyses
CREATE POLICY "Users can view their own analyses" ON analyses
    FOR SELECT USING (auth.uid()::text = user_id);

-- Create a policy that allows users to insert their own analyses
CREATE POLICY "Users can insert their own analyses" ON analyses
    FOR INSERT WITH CHECK (auth.uid()::text = user_id);

-- Create a policy that allows users to update their own analyses
CREATE POLICY "Users can update their own analyses" ON analyses
    FOR UPDATE USING (auth.uid()::text = user_id);

-- Create a policy that allows users to delete their own analyses
CREATE POLICY "Users can delete their own analyses" ON analyses
    FOR DELETE USING (auth.uid()::text = user_id);

-- For development purposes, you might want to temporarily disable RLS
-- ALTER TABLE analyses DISABLE ROW LEVEL SECURITY;

-- Optional: Create a function to automatically update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create a trigger to automatically update the updated_at timestamp
CREATE TRIGGER update_analyses_updated_at
    BEFORE UPDATE ON analyses
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();