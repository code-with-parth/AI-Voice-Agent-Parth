'use client'

import Link from 'next/link'
import { useFormState } from 'react-dom'

import { signUp } from '../actions'
import { SubmitButton } from '../_components/SubmitButton'

const initialState: { error: string | null; success: string | null } = {
  error: null,
  success: null
}

export function SignUpForm() {
  const [state, formAction] = useFormState(signUp, initialState)

  return (
    <div className="w-full max-w-md rounded-xl border border-slate-800 bg-slate-900/50 p-6 shadow">
      <h1 className="text-2xl font-semibold">Create your account</h1>
      <p className="mt-1 text-sm text-slate-300">Sign up with email and password.</p>

      <form action={formAction} className="mt-6 space-y-4">
        <div className="space-y-1">
          <label htmlFor="full_name" className="text-sm text-slate-200">
            Full name
          </label>
          <input
            id="full_name"
            name="full_name"
            type="text"
            autoComplete="name"
            required
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-indigo-500 focus:ring-2"
          />
        </div>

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
            autoComplete="new-password"
            required
            className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-slate-100 outline-none ring-indigo-500 focus:ring-2"
          />
          <p className="text-xs text-slate-400">Minimum 8 characters.</p>
        </div>

        <div className="space-y-1">
          <label htmlFor="confirm_password" className="text-sm text-slate-200">
            Confirm password
          </label>
          <input
            id="confirm_password"
            name="confirm_password"
            type="password"
            autoComplete="new-password"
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

        <SubmitButton>Create account</SubmitButton>
      </form>

      <p className="mt-4 text-sm text-slate-300">
        Already have an account?{' '}
        <Link href="/sign-in" className="font-medium text-indigo-300 hover:text-indigo-200">
          Sign in
        </Link>
      </p>
    </div>
  )
}
