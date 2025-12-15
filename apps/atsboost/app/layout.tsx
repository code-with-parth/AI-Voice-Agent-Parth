import type { Metadata } from 'next'
import { Inter } from 'next/font/google'
import './globals.css'
import { Header } from '@/components/layout/header'
import { Footer } from '@/components/layout/footer'

const inter = Inter({ subsets: ['latin'] })

export const metadata: Metadata = {
  title: 'ATSBoost - AI-Powered Resume Optimization',
  description: 'Boost your chances of getting through ATS systems with AI-powered resume optimization and personalized recommendations.',
  keywords: ['ATS', 'resume', 'AI', 'job search', 'career', 'optimization'],
  authors: [{ name: 'ATSBoost Team' }],
  openGraph: {
    title: 'ATSBoost - AI-Powered Resume Optimization',
    description: 'Boost your chances of getting through ATS systems with AI-powered resume optimization.',
    type: 'website',
  },
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className={inter.className}>
        <div className="flex min-h-screen flex-col">
          <Header />
          <main className="flex-1">
            {children}
          </main>
          <Footer />
        </div>
      </body>
    </html>
  )
}
