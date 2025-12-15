import { redirect } from 'next/navigation'

import { createSupabaseServerComponentClient } from '@/lib/supabase/server'

export const dynamic = 'force-dynamic'

export default async function HomePage() {
  const supabase = createSupabaseServerComponentClient()
  const {
    data: { session }
  } = await supabase.auth.getSession()

  if (session) redirect('/dashboard')
  redirect('/sign-in')
}
