import { NextRequest, NextResponse } from 'next/server';
import { supabase } from '@/lib/supabase';
import { PDFDocument, PDFPage, rgb } from 'pdf-lib';

async function generatePDF(resume: string): Promise<Uint8Array> {
  const pdfDoc = await PDFDocument.create();
  const page = pdfDoc.addPage([595, 842]); // A4 size
  const { height } = page.getSize();

  const fontSize = 10;
  const lineHeight = fontSize * 1.4;
  const marginX = 40;
  const marginY = 40;
  const maxWidth = 595 - marginX * 2;

  // Split text into lines that fit within page width
  const lines = resume.split('\n');
  let yPosition = height - marginY;

  for (const line of lines) {
    // Simple word wrapping
    const words = line.split(' ');
    let currentLine = '';

    for (const word of words) {
      const testLine = currentLine + (currentLine ? ' ' : '') + word;
      // Rough estimate: each character is about 5 pixels wide at fontSize 10
      if (testLine.length * 5 > maxWidth) {
        if (currentLine) {
          // Check if we need a new page
          if (yPosition - lineHeight < marginY) {
            const newPage = pdfDoc.addPage([595, 842]);
            yPosition = height - marginY;
          }

          page.drawText(currentLine, {
            x: marginX,
            y: yPosition,
            size: fontSize,
            color: rgb(0, 0, 0),
          });
          yPosition -= lineHeight;
        }
        currentLine = word;
      } else {
        currentLine = testLine;
      }
    }

    if (currentLine) {
      // Check if we need a new page
      if (yPosition - lineHeight < marginY) {
        const newPage = pdfDoc.addPage([595, 842]);
        yPosition = height - marginY;
      }

      page.drawText(currentLine, {
        x: marginX,
        y: yPosition,
        size: fontSize,
        color: rgb(0, 0, 0),
      });
      yPosition -= lineHeight;
    }
  }

  return pdfDoc.save();
}

export async function GET(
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
    const { data: resumeVersion, error } = await supabase
      .from('resume_versions')
      .select('*, analyses:analysis_id(job_title)')
      .eq('id', versionId)
      .eq('user_id', session.user.id)
      .single();

    if (error || !resumeVersion) {
      return NextResponse.json({ error: 'Resume version not found' }, { status: 404 });
    }

    // Generate PDF
    const pdfBytes = await generatePDF(resumeVersion.optimized_resume);

    // Return PDF with proper headers
    const headers = new Headers();
    headers.set('Content-Type', 'application/pdf');
    headers.set(
      'Content-Disposition',
      `attachment; filename="resume-${resumeVersion.analyses?.job_title || 'download'}-v${resumeVersion.version_number}.pdf"`
    );
    headers.set('Content-Length', pdfBytes.length.toString());

    return new NextResponse(Buffer.from(pdfBytes), {
      status: 200,
      headers,
    });
  } catch (error) {
    console.error('PDF generation error:', error);
    return NextResponse.json(
      { error: 'Failed to generate PDF' },
      { status: 500 }
    );
  }
}
