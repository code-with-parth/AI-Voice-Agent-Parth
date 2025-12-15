'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';

export default function Home() {
  const router = useRouter();

  useEffect(() => {
    // Redirect to dashboard after a brief delay
    const timer = setTimeout(() => {
      router.push('/dashboard');
    }, 500);

    return () => clearTimeout(timer);
  }, [router]);

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 flex items-center justify-center">
      <div className="text-center">
        <h1 className="text-4xl font-bold text-gray-900 mb-4">Resume Optimizer</h1>
        <p className="text-xl text-gray-600 mb-8">
          Redirecting you to the dashboard...
        </p>
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto"></div>
        <p className="mt-8 text-gray-600">
          If you are not redirected,{' '}
          <Link href="/dashboard" className="text-blue-600 hover:text-blue-700 font-medium">
            click here
          </Link>
          .
        </p>
      </div>
    </div>
  );
}
