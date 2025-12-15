# Implementation Notes: Resume History & PDF Download with Supabase Auth

## Overview
This is a complete Next.js 15+ TypeScript application implementing a Resume Optimizer with the following features:
- Resume analysis with ATS scoring
- Multiple resume versions management
- History view with pagination
- PDF download functionality
- User authentication with Supabase
- Row-Level Security for data privacy

## Architecture

### Database Schema (PostgreSQL via Supabase)

#### `analyses` Table
Stores the main analysis records linked to a user and job title.
- `id` (UUID, PK)
- `user_id` (UUID, FK to auth.users)
- `job_title` (TEXT)
- `job_description` (TEXT)
- `original_resume` (TEXT)
- `ats_score` (INTEGER, 0-100)
- `created_at` (TIMESTAMPTZ)
- `updated_at` (TIMESTAMPTZ)

Indexes: `(user_id, created_at DESC)`

#### `resume_versions` Table
Stores multiple optimized resume versions per analysis.
- `id` (UUID, PK)
- `analysis_id` (UUID, FK to analyses)
- `user_id` (UUID, FK to auth.users)
- `optimized_resume` (TEXT)
- `cover_letter` (TEXT)
- `version_number` (INTEGER)
- `revision_notes` (TEXT, nullable)
- `created_at` (TIMESTAMPTZ)
- `updated_at` (TIMESTAMPTZ)

Unique constraint: `(analysis_id, version_number)`
Indexes: `(analysis_id, version_number DESC)`, `(user_id, created_at DESC)`

### Row-Level Security (RLS)
Both tables have RLS policies enabled:
- Users can only SELECT analyses/versions where `user_id = auth.uid()`
- Users can only INSERT analyses/versions where `user_id = auth.uid()`
- Users can only UPDATE/DELETE their own records

### Database Functions
- `get_next_version_number(p_analysis_id UUID)` - Returns the next version number for an analysis
- Auto-update trigger on `updated_at` columns

## API Routes

### GET `/api/resume/[versionId]/download`
Generates a PDF of the optimized resume and returns it as a file download.

**Authorization:**
- Requires user session from Supabase auth
- Returns 401 if not authenticated
- Returns 404 if version not found
- Returns 403 if version doesn't belong to user

**Response:**
- `Content-Type: application/pdf`
- `Content-Disposition: attachment; filename=...`
- PDF binary data

**PDF Generation:**
- Uses `pdf-lib` for PDF creation
- A4 page size (595x842 points)
- 40px margins
- 10pt font with 1.4x line height
- Automatic word wrapping
- Multi-page support

### POST `/api/resume/[versionId]/duplicate`
Creates a new version by duplicating an existing one.

**Authorization:**
- Requires user session from Supabase auth
- Returns 401 if not authenticated
- Returns 404 if version not found
- Returns 403 if version doesn't belong to user

**Request Body:** Empty

**Response:**
```json
{
  "id": "uuid",
  "analysis_id": "uuid",
  "user_id": "uuid",
  "optimized_resume": "...",
  "cover_letter": "...",
  "version_number": 2,
  "revision_notes": "Duplicated from version 1",
  "created_at": "2024-...",
  "updated_at": "2024-..."
}
```

## Pages

### `/` (Home)
Redirects to `/dashboard`

### `/auth/login`
User login page
- Email/password form
- Supabase auth integration
- Redirect to signup

### `/auth/signup`
User registration page
- Email/password/confirm password form
- Email verification required
- Redirect to login after signup

### `/dashboard`
Main dashboard
- Quick links to create analysis, view history, manage settings
- Card-based UI showing available actions

### `/dashboard/new-analysis`
Create a new resume analysis
- Form with fields: job title, job description, resume text
- Calculates ATS score (simplified; should integrate with AI)
- Creates analysis and initial resume version
- Redirects to history on success

### `/dashboard/history`
View all past analyses
- Paginated list (10 per page)
- Shows: job title, ATS score, creation date, version count
- Click to open detail drawer
- Quick download/duplicate buttons
- Empty state when no analyses

### `/dashboard/settings`
Account management
- Display email address
- Sign out button
- Delete account button

## Components

### `HistoryDetailDrawer`
Right-side drawer showing analysis details
- Version selector (tabs)
- Resume and cover letter tabs
- Download button
- Duplicate button
- Revision notes display
- Click backdrop to close

### `EmptyState`
Displayed when no analyses exist
- Icon and message
- Link to create new analysis

## Key Features

### Authorization
- Every page checks authentication and redirects to login if needed
- Every API route checks session and returns 401 if unauthorized
- Database RLS ensures data isolation at the database level
- Version checks on download/duplicate to prevent unauthorized access (returns 404)

### PDF Download
- Professional formatting with margins and line spacing
- Automatic text wrapping for readability
- A4 page size
- Filename includes job title and version number
- Proper HTTP headers for file download

### History Pagination
- 10 items per page
- Page buttons (max 5 visible at once)
- Previous/Next buttons
- Total count display
- Efficient database queries with OFFSET/LIMIT

### Empty States
- History page shows empty state card when no analyses
- Graceful error handling with user-friendly messages

## Installation & Setup

1. Install dependencies:
   ```bash
   npm install
   ```

2. Create `.env.local` with Supabase credentials:
   ```
   NEXT_PUBLIC_SUPABASE_URL=https://your-project.supabase.co
   NEXT_PUBLIC_SUPABASE_ANON_KEY=your-anon-key
   ```

3. Run the SQL migration in Supabase SQL editor:
   - Copy contents of `/migrations/001_init_schema.sql`
   - Run in Supabase SQL editor
   - This creates tables, indexes, RLS policies, and functions

4. Run development server:
   ```bash
   npm run dev
   ```

5. Open http://localhost:3000

## Testing Checklist

- [ ] Sign up with email/password
- [ ] Confirm email in Supabase (development mode auto-confirms)
- [ ] Login with credentials
- [ ] Create a new analysis
- [ ] View history page
- [ ] Click on an analysis to open drawer
- [ ] Switch between resume and cover letter tabs
- [ ] Switch between versions
- [ ] Download PDF - should trigger download with proper filename
- [ ] Duplicate version - should create new version
- [ ] Pagination - navigate between pages
- [ ] Logout from settings
- [ ] Try accessing history while logged out - should redirect to login
- [ ] Try accessing another user's resume via direct URL - should get 404

## Performance Considerations

- History queries use indexed columns (user_id, created_at)
- Version queries use indexed columns (analysis_id, version_number)
- Pagination limits results to 10 per page
- PDF generation is done on-demand (not pre-generated)
- Static pages pre-rendered at build time

## Security Considerations

- Supabase Auth provides secure session management
- RLS policies enforce data isolation at database level
- API routes verify session before returning data
- No sensitive data returned in responses (user IDs visible but safe)
- HTTPS recommended in production
- API rate limiting recommended (not implemented - add middleware)

## Future Enhancements

1. AI-powered resume optimization
   - Integrate with Claude/GPT API
   - Extract keywords from job description
   - Generate truly optimized resume

2. Real ATS scoring
   - Use keyword matching against job description
   - Calculate relevance score

3. Additional export formats
   - Word (.docx)
   - Google Docs
   - Rich formatting in PDF

4. Advanced features
   - Bulk analysis
   - Cover letter customization UI
   - Version comparison
   - LinkedIn import

5. Performance improvements
   - Redis caching for frequently accessed versions
   - Background job for PDF generation
   - CDN for asset serving

## Notes on Code Quality

- TypeScript used throughout for type safety
- React best practices (hooks, memoization where needed)
- Proper error handling with user-friendly messages
- No hardcoded URLs or credentials
- Environment variables for configuration
- Responsive design with Tailwind CSS
- Accessibility considerations (semantic HTML, alt text, etc.)

## Deployment

### Vercel (Recommended)
```bash
git push origin feat-resume-versions-history-pdf-download-supabase-auth
# Create new deployment in Vercel, connect to Git
# Set environment variables in Vercel dashboard
```

### Self-hosted
```bash
npm run build
npm start
```

Environment variables must be set before deployment.
