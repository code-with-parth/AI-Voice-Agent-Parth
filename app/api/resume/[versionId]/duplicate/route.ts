import { NextRequest, NextResponse } from 'next/server';
import { supabase } from '@/lib/supabase';

export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ versionId: string }> }
) {
  try {
    // Get the user session
    const {
      data: { session },
    } = await supabase.auth.getSession();

    if (!session) {
      return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });
    }

    const { versionId } = await params;

    // Fetch the resume version with authorization check
    const { data: originalVersion, error: fetchError } = await supabase
      .from('resume_versions')
      .select('*')
      .eq('id', versionId)
      .eq('user_id', session.user.id)
      .single();

    if (fetchError || !originalVersion) {
      return NextResponse.json({ error: 'Resume version not found' }, { status: 404 });
    }

    // Get the next version number
    const { data: nextVersionData } = await supabase.rpc('get_next_version_number', {
      p_analysis_id: originalVersion.analysis_id,
    });

    const newVersionNumber = nextVersionData || originalVersion.version_number + 1;

    // Create a new version
    const { data: newVersion, error: insertError } = await supabase
      .from('resume_versions')
      .insert({
        analysis_id: originalVersion.analysis_id,
        user_id: session.user.id,
        optimized_resume: originalVersion.optimized_resume,
        cover_letter: originalVersion.cover_letter,
        version_number: newVersionNumber,
        revision_notes: `Duplicated from version ${originalVersion.version_number}`,
      })
      .select()
      .single();

    if (insertError || !newVersion) {
      console.error('Insert error:', insertError);
      return NextResponse.json({ error: 'Failed to duplicate version' }, { status: 500 });
    }

    return NextResponse.json(newVersion, { status: 201 });
  } catch (error) {
    console.error('Duplicate version error:', error);
    return NextResponse.json(
      { error: 'Failed to duplicate resume version' },
      { status: 500 }
    );
  }
}
