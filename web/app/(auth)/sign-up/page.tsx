import { redirect } from 'next/navigation'

import { createSupabaseServerComponentClient } from '@/lib/supabase/server'

import { SignUpForm } from './SignUpForm'

export const dynamic = 'force-dynamic'

export default async function SignUpPage() {
  const supabase = createSupabaseServerComponentClient()
  const {
    data: { session }
  } = await supabase.auth.getSession()

  if (session) redirect('/dashboard')

  return (
    <main className="flex min-h-screen items-center justify-center px-4 py-10">
      <SignUpForm />
    </main>
  )
}
