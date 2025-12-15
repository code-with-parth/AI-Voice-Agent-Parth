'use client'

import Link from 'next/link'
import { useFormState } from 'react-dom'

import { signIn } from '../actions'
import { SubmitButton } from '../_components/SubmitButton'

const initialState: { error: string | null; success: string | null } = {
  error: null,
  success: null
}

export function SignInForm() {
  const [state, formAction] = useFormState(signIn, initialState)

  return (
    <div className="w-full max-w-md rounded-xl border border-slate-800 bg-slate-900/50 p-6 shadow">
      <h1 className="text-2xl font-semibold">Sign in</h1>
      <p className="mt-1 text-sm text-slate-300">Welcome back. Sign in to continue.</p>

      <form action={formAction} className="mt-6 space-y-4">
        <div className="space-y-1">
          <label htmlFor="email" className="text-sm text-slate-200">
            Email
          </label>
          <input
            id="email"
            name="email"
            type="email"
            autoComplete="email"
            required
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-indigo-500 focus:ring-2"
          />
        </div>

        <div className="space-y-1">
          <label htmlFor="password" className="text-sm text-slate-200">
            Password
          </label>
          <input
            id="password"
            name="password"
            type="password"
            autoComplete="current-password"
            required
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-indigo-500 focus:ring-2"
          />
        </div>

        {state.error ? (
          <p className="rounded-md border border-rose-900/50 bg-rose-950/40 px-3 py-2 text-sm text-rose-200">
            {state.error}
          </p>
        ) : null}

        {state.success ? (
          <p className="rounded-md border border-emerald-900/50 bg-emerald-950/40 px-3 py-2 text-sm text-emerald-200">
            {state.success}
          </p>
        ) : null}

        <SubmitButton>Sign in</SubmitButton>
      </form>

      <p className="mt-4 text-sm text-slate-300">
        Don&apos;t have an account?{' '}
        <Link href="/sign-up" className="font-medium text-indigo-300 hover:text-indigo-200">
          Sign up
        </Link>
      </p>
    </div>
  )
}
