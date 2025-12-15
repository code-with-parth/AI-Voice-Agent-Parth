import { cookies } from 'next/headers'
import {
  createRouteHandlerClient,
  createServerActionClient,
  createServerComponentClient
} from '@supabase/auth-helpers-nextjs'

export function createSupabaseServerComponentClient() {
  return createServerComponentClient({ cookies })
}

export function createSupabaseServerActionClient() {
  return createServerActionClient({ cookies })
}

export function createSupabaseRouteHandlerClient() {
  return createRouteHandlerClient({ cookies })
}
