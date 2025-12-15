'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { supabase } from '@/lib/supabase';
import Link from 'next/link';

export default function NewAnalysisPage() {
  const router = useRouter();
  const [jobTitle, setJobTitle] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [resume, setResume] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const checkAuth = async () => {
      const {
        data: { session },
      } = await supabase.auth.getSession();

      if (!session) {
        router.push('/auth/login');
      }
    };

    checkAuth();
  }, [router]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setLoading(true);
      setError(null);

      const {
        data: { session },
      } = await supabase.auth.getSession();

      if (!session) {
        router.push('/auth/login');
        return;
      }

      // Calculate ATS score (simplified - in production this would use an AI service)
      const atsScore = Math.floor(Math.random() * 40) + 60;

      // Create analysis
      const { data: analysis, error: analysisError } = await supabase
        .from('analyses')
        .insert({
          user_id: session.user.id,
          job_title: jobTitle,
          job_description: jobDescription,
          original_resume: resume,
          ats_score: atsScore,
        })
        .select()
        .single();

      if (analysisError || !analysis) {
        setError('Failed to create analysis');
        return;
      }

      // Create an optimized resume (simplified - in production this would use an AI service)
      const optimizedResume = `OPTIMIZED RESUME FOR: ${jobTitle}\n\n${resume}\n\n[This is an optimized version based on the job description]`;
      const coverLetter = `Dear Hiring Manager,\n\nI am interested in the ${jobTitle} position.\n\n[Cover letter content]\n\nBest regards`;

      const { error: versionError } = await supabase
        .from('resume_versions')
        .insert({
          analysis_id: analysis.id,
          user_id: session.user.id,
          optimized_resume: optimizedResume,
          cover_letter: coverLetter,
          version_number: 1,
          revision_notes: 'Initial analysis',
        });

      if (versionError) {
        setError('Failed to create resume version');
        return;
      }

      // Redirect to history
      router.push('/dashboard/history');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create analysis');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 py-12 px-4 sm:px-6 lg:px-8">
      <div className="max-w-2xl mx-auto">
        <Link href="/dashboard" className="text-blue-600 hover:text-blue-700 mb-6 inline-block">
          ← Back to Dashboard
        </Link>

        <h1 className="text-3xl font-bold text-gray-900 mb-8">Create New Analysis</h1>

        <form onSubmit={handleSubmit} className="bg-white rounded-lg shadow p-6 space-y-6">
          {error && (
            <div className="rounded-md bg-red-50 p-4">
              <p className="text-sm text-red-800">{error}</p>
            </div>
          )}

          <div>
            <label htmlFor="jobTitle" className="block text-sm font-medium text-gray-700">
              Job Title
            </label>
            <input
              id="jobTitle"
              type="text"
              required
              value={jobTitle}
              onChange={(e) => setJobTitle(e.target.value)}
              placeholder="e.g., Senior Software Engineer"
              className="mt-1 block w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-blue-500 focus:border-blue-500"
            />
          </div>

          <div>
            <label htmlFor="jobDescription" className="block text-sm font-medium text-gray-700">
              Job Description
            </label>
            <textarea
              id="jobDescription"
              required
              value={jobDescription}
              onChange={(e) => setJobDescription(e.target.value)}
              placeholder="Paste the full job description here..."
              rows={6}
              className="mt-1 block w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-blue-500 focus:border-blue-500"
            />
          </div>

          <div>
            <label htmlFor="resume" className="block text-sm font-medium text-gray-700">
              Your Resume
            </label>
            <textarea
              id="resume"
              required
              value={resume}
              onChange={(e) => setResume(e.target.value)}
              placeholder="Paste your resume here..."
              rows={8}
              className="mt-1 block w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-blue-500 focus:border-blue-500"
            />
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full flex justify-center py-2 px-4 border border-transparent rounded-md shadow-sm text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500 disabled:opacity-50"
          >
            {loading ? 'Creating Analysis...' : 'Create Analysis'}
          </button>
        </form>
      </div>
    </div>
  );
}
