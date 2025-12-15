import { revalidatePath } from 'next/cache'
import { redirect } from 'next/navigation'

import { signOut } from '@/app/(auth)/actions'
import { SaveButton } from '@/app/dashboard/_components/SaveButton'
import { createSupabaseServerActionClient, createSupabaseServerComponentClient } from '@/lib/supabase/server'

export const dynamic = 'force-dynamic'

type Profile = {
  id: string
  full_name: string | null
  title: string | null
  industry: string | null
  plan: string
  analyses_monthly_used: number
  created_at: string
  updated_at: string
}

async function getOrCreateProfile(userId: string, fullName?: string | null) {
  const supabase = createSupabaseServerComponentClient()

  const { data: profile } = await supabase
    .from('profiles')
    .select(
      'id, full_name, title, industry, plan, analyses_monthly_used, created_at, updated_at'
    )
    .eq('id', userId)
    .maybeSingle()

  if (profile) return profile as Profile

  await supabase.from('profiles').insert({ id: userId, full_name: fullName ?? null })

  const { data: created } = await supabase
    .from('profiles')
    .select(
      'id, full_name, title, industry, plan, analyses_monthly_used, created_at, updated_at'
    )
    .eq('id', userId)
    .single()

  return created as Profile
}

async function updateProfile(formData: FormData) {
  'use server'

  const fullName = String(formData.get('full_name') ?? '').trim()
  const title = String(formData.get('title') ?? '').trim()
  const industry = String(formData.get('industry') ?? '').trim()
  const plan = String(formData.get('plan') ?? '').trim()

  if (!fullName) {
    redirect('/dashboard?error=full_name')
  }

  const supabase = createSupabaseServerActionClient()

  const {
    data: { user }
  } = await supabase.auth.getUser()

  if (!user) {
    redirect('/sign-in')
  }

  const { error } = await supabase
    .from('profiles')
    .update({
      full_name: fullName,
      title: title || null,
      industry: industry || null,
      plan: plan || 'free'
    })
    .eq('id', user.id)

  if (error) {
    redirect(`/dashboard?error=${encodeURIComponent(error.message)}`)
  }

  revalidatePath('/dashboard')
}

export default async function DashboardPage({
  searchParams
}: {
  searchParams?: { error?: string; success?: string }
}) {
  const supabase = createSupabaseServerComponentClient()
  const {
    data: { session }
  } = await supabase.auth.getSession()

  if (!session) {
    redirect('/sign-in')
  }

  const profile = await getOrCreateProfile(
    session.user.id,
    (session.user.user_metadata?.full_name as string | undefined) ?? null
  )

  const errorMessage = searchParams?.error
    ? searchParams.error === 'full_name'
      ? 'Full name is required.'
      : searchParams.error
    : null

  return (
    <main className="mx-auto flex min-h-screen w-full max-w-3xl flex-col gap-6 px-4 py-10">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-3xl font-semibold">Dashboard</h1>
          <p className="mt-1 text-sm text-slate-300">
            Signed in as <span className="font-medium text-slate-100">{session.user.email}</span>
          </p>
        </div>

        <form action={signOut}>
          <button
            type="submit"
            className="rounded-md border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200 hover:bg-slate-800"
          >
            Sign out
          </button>
        </form>
      </header>

      {errorMessage ? (
        <p className="rounded-md border border-rose-900/50 bg-rose-950/40 px-3 py-2 text-sm text-rose-200">
          {errorMessage}
        </p>
      ) : null}

      <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
        <h2 className="text-lg font-semibold">Profile</h2>
        <p className="mt-1 text-sm text-slate-300">
          Update your profile details. Changes are saved to Supabase and reflected immediately.
        </p>

        <form action={updateProfile} className="mt-6 grid gap-4">
          <div className="grid gap-1">
            <label htmlFor="full_name" className="text-sm text-slate-200">
              Full name
            </label>
            <input
              id="full_name"
              name="full_name"
              defaultValue={profile.full_name ?? ''}
              required
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-emerald-500 focus:ring-2"
            />
          </div>

          <div className="grid gap-1">
            <label htmlFor="title" className="text-sm text-slate-200">
              Title
            </label>
            <input
              id="title"
              name="title"
              defaultValue={profile.title ?? ''}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-emerald-500 focus:ring-2"
            />
          </div>

          <div className="grid gap-1">
            <label htmlFor="industry" className="text-sm text-slate-200">
              Industry
            </label>
            <input
              id="industry"
              name="industry"
              defaultValue={profile.industry ?? ''}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-emerald-500 focus:ring-2"
            />
          </div>

          <div className="grid gap-1">
            <label htmlFor="plan" className="text-sm text-slate-200">
              Plan
            </label>
            <select
              id="plan"
              name="plan"
              defaultValue={profile.plan ?? 'free'}
              className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-emerald-500 focus:ring-2"
            >
              <option value="free">Free</option>
              <option value="pro">Pro</option>
              <option value="enterprise">Enterprise</option>
            </select>
          </div>

          <div className="grid gap-2 rounded-md border border-slate-800 bg-slate-950/40 p-4 text-sm">
            <div className="flex items-center justify-between">
              <span className="text-slate-300">Analyses used this month</span>
              <span className="font-medium text-slate-100">{profile.analyses_monthly_used}</span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-300">Last updated</span>
              <span className="font-medium text-slate-100">
                {new Date(profile.updated_at).toLocaleString()}
              </span>
            </div>
          </div>

          <div className="flex items-center justify-end">
            <SaveButton />
          </div>
        </form>
      </section>
    </main>
  )
}
