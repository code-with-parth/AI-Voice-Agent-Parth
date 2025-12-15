'use server'

import { headers } from 'next/headers'
import { redirect } from 'next/navigation'

import { createSupabaseServerActionClient } from '@/lib/supabase/server'

type AuthFormState = {
  error: string | null
  success: string | null
}

function isValidEmail(email: string) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)
}

export async function signIn(
  _prevState: AuthFormState,
  formData: FormData
): Promise<AuthFormState> {
  const email = String(formData.get('email') ?? '').trim()
  const password = String(formData.get('password') ?? '')

  if (!isValidEmail(email)) {
    return { error: 'Please enter a valid email address.', success: null }
  }

  if (password.length < 8) {
    return { error: 'Password must be at least 8 characters.', success: null }
  }

  const supabase = createSupabaseServerActionClient()
  const { error } = await supabase.auth.signInWithPassword({ email, password })

  if (error) {
    return { error: error.message, success: null }
  }

  redirect('/dashboard')
}

export async function signUp(
  _prevState: AuthFormState,
  formData: FormData
): Promise<AuthFormState> {
  const fullName = String(formData.get('full_name') ?? '').trim()
  const email = String(formData.get('email') ?? '').trim()
  const password = String(formData.get('password') ?? '')
  const confirmPassword = String(formData.get('confirm_password') ?? '')

  if (!fullName) {
    return { error: 'Please enter your name.', success: null }
  }

  if (!isValidEmail(email)) {
    return { error: 'Please enter a valid email address.', success: null }
  }

  if (password.length < 8) {
    return { error: 'Password must be at least 8 characters.', success: null }
  }

  if (password !== confirmPassword) {
    return { error: 'Passwords do not match.', success: null }
  }

  const origin = headers().get('origin')
  const supabase = createSupabaseServerActionClient()

  const { data, error } = await supabase.auth.signUp({
    email,
    password,
    options: {
      data: { full_name: fullName },
      emailRedirectTo: origin ? `${origin}/callback` : undefined
    }
  })

  if (error) {
    return { error: error.message, success: null }
  }

  if (data.session) {
    redirect('/dashboard')
  }

  return {
    error: null,
    success: 'Account created. Please check your email to confirm your address.'
  }
}

export async function signOut() {
  const supabase = createSupabaseServerActionClient()
  await supabase.auth.signOut()
  redirect('/sign-in')
}
