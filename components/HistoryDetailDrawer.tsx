'use client';

import { useState } from 'react';

interface ResumeVersion {
  id: string;
  version_number: number;
  optimized_resume: string;
  cover_letter: string;
  revision_notes: string | null;
  created_at: string;
}

interface Analysis {
  id: string;
  job_title: string;
  created_at: string;
  resume_versions: ResumeVersion[];
  ats_score: number;
}

interface HistoryDetailDrawerProps {
  analysis: Analysis;
  selectedVersion: ResumeVersion;
  onClose: () => void;
  onVersionSelect: (version: ResumeVersion) => void;
  onDownload: (versionId: string) => void;
  onDuplicate: (versionId: string) => void;
}

export default function HistoryDetailDrawer({
  analysis,
  selectedVersion,
  onClose,
  onVersionSelect,
  onDownload,
  onDuplicate,
}: HistoryDetailDrawerProps) {
  const [activeTab, setActiveTab] = useState<'resume' | 'cover-letter'>('resume');

  return (
    <div className="fixed inset-0 z-50">
      {/* Backdrop */}
      <div
        className="absolute inset-0 bg-black/50"
        onClick={onClose}
      ></div>

      {/* Drawer */}
      <div className="absolute right-0 top-0 bottom-0 w-full max-w-2xl bg-white shadow-xl flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between p-6 border-b">
          <div>
            <h2 className="text-2xl font-bold text-gray-900">{analysis.job_title}</h2>
            <p className="mt-1 text-sm text-gray-600">
              Analysis from {new Date(analysis.created_at).toLocaleDateString()}
            </p>
          </div>
          <button
            onClick={onClose}
            className="text-gray-400 hover:text-gray-600 text-2xl"
          >
            ✕
          </button>
        </div>

        {/* Version selector */}
        <div className="border-b px-6 py-4">
          <p className="text-sm font-medium text-gray-700 mb-3">Select Version:</p>
          <div className="flex flex-wrap gap-2">
            {analysis.resume_versions.map((version) => (
              <button
                key={version.id}
                onClick={() => onVersionSelect(version)}
                className={`px-3 py-2 rounded text-sm font-medium transition-colors ${
                  selectedVersion.id === version.id
                    ? 'bg-blue-600 text-white'
                    : 'bg-gray-200 text-gray-900 hover:bg-gray-300'
                }`}
              >
                v{version.version_number}
              </button>
            ))}
          </div>
          {selectedVersion.revision_notes && (
            <p className="mt-3 text-sm text-gray-600 italic">
              Notes: {selectedVersion.revision_notes}
            </p>
          )}
        </div>

        {/* Action buttons */}
        <div className="flex gap-2 px-6 py-4 border-b">
          <button
            onClick={() => onDownload(selectedVersion.id)}
            className="flex-1 px-4 py-2 bg-green-600 text-white rounded hover:bg-green-700 font-medium"
          >
            Download PDF
          </button>
          <button
            onClick={() => onDuplicate(selectedVersion.id)}
            className="flex-1 px-4 py-2 bg-gray-600 text-white rounded hover:bg-gray-700 font-medium"
          >
            Duplicate
          </button>
        </div>

        {/* Content tabs */}
        <div className="flex gap-4 px-6 py-4 border-b">
          <button
            onClick={() => setActiveTab('resume')}
            className={`px-4 py-2 font-medium border-b-2 ${
              activeTab === 'resume'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-gray-600 hover:text-gray-900'
            }`}
          >
            Optimized Resume
          </button>
          <button
            onClick={() => setActiveTab('cover-letter')}
            className={`px-4 py-2 font-medium border-b-2 ${
              activeTab === 'cover-letter'
                ? 'border-blue-600 text-blue-600'
                : 'border-transparent text-gray-600 hover:text-gray-900'
            }`}
          >
            Cover Letter
          </button>
        </div>

        {/* Content area */}
        <div className="flex-1 overflow-y-auto px-6 py-4">
          {activeTab === 'resume' ? (
            <div className="prose prose-sm max-w-none">
              <pre className="bg-gray-50 p-4 rounded border border-gray-200 overflow-x-auto text-xs leading-relaxed whitespace-pre-wrap break-words">
                {selectedVersion.optimized_resume}
              </pre>
            </div>
          ) : (
            <div className="prose prose-sm max-w-none">
              <pre className="bg-gray-50 p-4 rounded border border-gray-200 overflow-x-auto text-xs leading-relaxed whitespace-pre-wrap break-words">
                {selectedVersion.cover_letter}
              </pre>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
