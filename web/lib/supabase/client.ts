import { createClientComponentClient } from '@supabase/auth-helpers-nextjs'

export function createSupabaseClientComponentClient() {
  return createClientComponentClient()
}
