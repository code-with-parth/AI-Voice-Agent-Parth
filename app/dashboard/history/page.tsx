'use client';

import { useState, useEffect } from 'react';
import { supabase } from '@/lib/supabase';
import { useRouter } from 'next/navigation';
import Link from 'next/link';
import HistoryDetailDrawer from '@/components/HistoryDetailDrawer';
import EmptyState from '@/components/EmptyState';

interface Analysis {
  id: string;
  job_title: string;
  created_at: string;
  resume_versions: ResumeVersion[];
  ats_score: number;
}

interface ResumeVersion {
  id: string;
  version_number: number;
  optimized_resume: string;
  cover_letter: string;
  revision_notes: string | null;
  created_at: string;
}

const ITEMS_PER_PAGE = 10;

export default function HistoryPage() {
  const router = useRouter();
  const [analyses, setAnalyses] = useState<Analysis[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [totalCount, setTotalCount] = useState(0);
  const [selectedAnalysis, setSelectedAnalysis] = useState<Analysis | null>(null);
  const [selectedVersion, setSelectedVersion] = useState<ResumeVersion | null>(null);

  // Check authentication
  useEffect(() => {
    const checkAuth = async () => {
      const {
        data: { session },
      } = await supabase.auth.getSession();

      if (!session) {
        router.push('/auth/login');
        return;
      }

      fetchAnalyses();
    };

    checkAuth();
  }, [router]);

  const fetchAnalyses = async () => {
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

      // Get total count
      const { count } = await supabase
        .from('analyses')
        .select('*', { count: 'exact', head: true })
        .eq('user_id', session.user.id);

      setTotalCount(count || 0);

      // Get paginated analyses
      const { data, error: fetchError } = await supabase
        .from('analyses')
        .select(
          `
          id,
          job_title,
          created_at,
          ats_score,
          resume_versions(
            id,
            version_number,
            optimized_resume,
            cover_letter,
            revision_notes,
            created_at
          )
        `
        )
        .eq('user_id', session.user.id)
        .order('created_at', { ascending: false })
        .range((page - 1) * ITEMS_PER_PAGE, page * ITEMS_PER_PAGE - 1);

      if (fetchError) {
        setError(fetchError.message);
        return;
      }

      setAnalyses(data as Analysis[]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch analyses');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAnalyses();
  }, [page]);

  const handlePageChange = (newPage: number) => {
    if (newPage > 0 && newPage <= Math.ceil(totalCount / ITEMS_PER_PAGE)) {
      setPage(newPage);
    }
  };

  const handleSelectAnalysis = (analysis: Analysis) => {
    setSelectedAnalysis(analysis);
    if (analysis.resume_versions && analysis.resume_versions.length > 0) {
      setSelectedVersion(analysis.resume_versions[0]);
    }
  };

  const handleDuplicate = async (versionId: string) => {
    try {
      const response = await fetch(`/api/resume/${versionId}/duplicate`, {
        method: 'POST',
      });

      if (!response.ok) {
        throw new Error('Failed to duplicate version');
      }

      // Refresh the analyses
      fetchAnalyses();
      alert('Version duplicated successfully!');
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Failed to duplicate version');
    }
  };

  const handleDownload = async (versionId: string) => {
    try {
      const response = await fetch(`/api/resume/${versionId}/download`);

      if (!response.ok) {
        throw new Error('Failed to download PDF');
      }

      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `resume-${selectedAnalysis?.job_title}-v${selectedVersion?.version_number}.pdf`;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      a.remove();
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Failed to download PDF');
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-gray-900 mx-auto mb-4"></div>
          <p className="text-gray-600">Loading your history...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="text-center">
          <p className="text-red-600">Error: {error}</p>
          <button
            onClick={fetchAnalyses}
            className="mt-4 px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (analyses.length === 0) {
    return <EmptyState />;
  }

  const totalPages = Math.ceil(totalCount / ITEMS_PER_PAGE);

  return (
    <div className="min-h-screen bg-gray-50 py-12 px-4 sm:px-6 lg:px-8">
      <div className="max-w-7xl mx-auto">
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900">Resume Analysis History</h1>
          <p className="mt-2 text-gray-600">
            View and manage your past resume analyses and optimized versions
          </p>
        </div>

        <div className="grid gap-6">
          {analyses.map((analysis) => (
            <div
              key={analysis.id}
              className="bg-white rounded-lg shadow hover:shadow-lg transition-shadow cursor-pointer"
              onClick={() => handleSelectAnalysis(analysis)}
            >
              <div className="p-6">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <h2 className="text-xl font-semibold text-gray-900">
                      {analysis.job_title}
                    </h2>
                    <div className="mt-2 flex items-center gap-4 text-sm text-gray-500">
                      <span>
                        Created: {new Date(analysis.created_at).toLocaleDateString()}
                      </span>
                      <span>ATS Score: {analysis.ats_score}%</span>
                      <span>Versions: {analysis.resume_versions?.length || 0}</span>
                    </div>
                  </div>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      handleSelectAnalysis(analysis);
                    }}
                    className="px-4 py-2 bg-blue-600 text-white rounded hover:bg-blue-700"
                  >
                    View Details
                  </button>
                </div>

                {analysis.resume_versions && analysis.resume_versions.length > 0 && (
                  <div className="mt-4 pt-4 border-t">
                    <p className="text-sm font-medium text-gray-700 mb-2">Latest Version:</p>
                    <div className="flex items-center gap-2">
                      <span className="text-sm text-gray-600">
                        v{analysis.resume_versions[0].version_number}
                      </span>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDownload(analysis.resume_versions[0].id);
                        }}
                        className="text-sm px-3 py-1 bg-green-600 text-white rounded hover:bg-green-700"
                      >
                        Download
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDuplicate(analysis.resume_versions[0].id);
                        }}
                        className="text-sm px-3 py-1 bg-gray-600 text-white rounded hover:bg-gray-700"
                      >
                        Duplicate
                      </button>
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Pagination */}
        <div className="mt-8 flex items-center justify-between">
          <div className="text-sm text-gray-600">
            Showing page {page} of {totalPages} ({totalCount} total)
          </div>
          <div className="flex gap-2">
            <button
              onClick={() => handlePageChange(page - 1)}
              disabled={page === 1}
              className="px-4 py-2 bg-gray-200 text-gray-900 rounded disabled:opacity-50 disabled:cursor-not-allowed hover:bg-gray-300"
            >
              Previous
            </button>
            {Array.from({ length: Math.min(5, totalPages) }, (_, i) => {
              const pageNum = Math.max(1, page - 2) + i;
              if (pageNum > totalPages) return null;
              return (
                <button
                  key={pageNum}
                  onClick={() => handlePageChange(pageNum)}
                  className={`px-4 py-2 rounded ${
                    pageNum === page
                      ? 'bg-blue-600 text-white'
                      : 'bg-gray-200 text-gray-900 hover:bg-gray-300'
                  }`}
                >
                  {pageNum}
                </button>
              );
            })}
            <button
              onClick={() => handlePageChange(page + 1)}
              disabled={page === totalPages}
              className="px-4 py-2 bg-gray-200 text-gray-900 rounded disabled:opacity-50 disabled:cursor-not-allowed hover:bg-gray-300"
            >
              Next
            </button>
          </div>
        </div>
      </div>

      {selectedAnalysis && selectedVersion && (
        <HistoryDetailDrawer
          analysis={selectedAnalysis}
          selectedVersion={selectedVersion}
          onClose={() => setSelectedAnalysis(null)}
          onVersionSelect={setSelectedVersion}
          onDownload={handleDownload}
          onDuplicate={handleDuplicate}
        />
      )}
    </div>
  );
}
