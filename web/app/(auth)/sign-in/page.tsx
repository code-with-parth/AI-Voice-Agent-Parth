import { redirect } from 'next/navigation'

import { createSupabaseServerComponentClient } from '@/lib/supabase/server'

import { SignInForm } from './SignInForm'

export const dynamic = 'force-dynamic'

export default async function SignInPage() {
  const supabase = createSupabaseServerComponentClient()
  const {
    data: { session }
  } = await supabase.auth.getSession()

  if (session) redirect('/dashboard')

  return (
    <main className="flex min-h-screen items-center justify-center px-4 py-10">
      <SignInForm />
    </main>
  )
}
