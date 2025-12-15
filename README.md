# Resume Optimizer

A modern, AI-powered resume optimization platform that analyzes your resume against job descriptions, generates optimized versions, and allows you to download them as PDFs.

## Features

- **Resume Analysis**: Analyze your resume against job descriptions to get an ATS score
- **Multiple Versions**: Create and manage multiple optimized resume versions
- **PDF Download**: Export optimized resumes as professional PDFs
- **History & Pagination**: View all your past analyses with pagination
- **Duplicate Versions**: Create new versions based on existing ones
- **Secure Authentication**: User authentication powered by Supabase
- **Row-Level Security**: Your data is private and secure

## Tech Stack

- **Frontend**: Next.js 15+ with TypeScript
- **Styling**: Tailwind CSS
- **Database**: Supabase (PostgreSQL)
- **PDF Generation**: pdf-lib
- **Authentication**: Supabase Auth
- **State Management**: React Hooks

## Setup

### Prerequisites

- Node.js 18+
- npm or yarn
- A Supabase project

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd resume-optimizer
```

2. Install dependencies:
```bash
npm install
```

3. Create a `.env.local` file with your Supabase credentials:
```bash
NEXT_PUBLIC_SUPABASE_URL=your_supabase_url
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_supabase_anon_key
```

4. Set up the database by running the migration in Supabase SQL editor:
```sql
-- Copy contents from migrations/001_init_schema.sql
```

5. Run the development server:
```bash
npm run dev
```

6. Open [http://localhost:3000](http://localhost:3000) in your browser

## Database Schema

### Tables

- **analyses**: Stores resume analyses with job title, description, and ATS score
  - `id` (UUID): Primary key
  - `user_id` (UUID): Foreign key to auth.users
  - `job_title` (TEXT): Job title analyzed against
  - `job_description` (TEXT): Job description text
  - `original_resume` (TEXT): Original resume text
  - `ats_score` (INTEGER): ATS score (0-100)
  - `created_at` (TIMESTAMPTZ): Creation timestamp
  - `updated_at` (TIMESTAMPTZ): Last update timestamp

- **resume_versions**: Stores multiple optimized resume versions per analysis
  - `id` (UUID): Primary key
  - `analysis_id` (UUID): Foreign key to analyses
  - `user_id` (UUID): Foreign key to auth.users
  - `optimized_resume` (TEXT): Optimized resume text
  - `cover_letter` (TEXT): Generated cover letter
  - `version_number` (INTEGER): Version number per analysis
  - `revision_notes` (TEXT): Notes about revisions
  - `created_at` (TIMESTAMPTZ): Creation timestamp
  - `updated_at` (TIMESTAMPTZ): Last update timestamp

### Row-Level Security (RLS)

All tables have RLS policies enabled to ensure users can only access their own data:
- Users can only SELECT/INSERT/UPDATE/DELETE their own analyses
- Users can only SELECT/INSERT/UPDATE/DELETE their own resume versions

## API Routes

### PDF Download
- **GET** `/api/resume/[versionId]/download`
- Returns a PDF of the optimized resume
- Requires authentication
- 403 if the version doesn't belong to the user

### Duplicate Version
- **POST** `/api/resume/[versionId]/duplicate`
- Creates a new version based on an existing one
- Requires authentication
- 403 if the version doesn't belong to the user

## Pages

- `/` - Home page (redirects to dashboard)
- `/auth/login` - User login
- `/auth/signup` - User registration
- `/dashboard` - Main dashboard
- `/dashboard/new-analysis` - Create new analysis
- `/dashboard/history` - View analysis history with pagination
- `/dashboard/settings` - Account settings

## Features in Detail

### History Page (`/dashboard/history`)

- Displays all past analyses in a paginated list
- Shows job title, ATS score, creation date, and version count
- Pagination with up to 10 items per page
- Click any analysis to view details in a drawer
- Download PDFs of optimized resumes
- Duplicate versions to create new variations
- Empty state when no analyses exist

### Detail Drawer

- Tab-based interface to view resume and cover letter
- Version selector to switch between versions
- Download button to export current version as PDF
- Duplicate button to create a new version
- Displays revision notes for each version
- Slide-out design with backdrop

### PDF Generation

- Professional formatting with proper margins and line spacing
- Automatic text wrapping for readability
- A4 page size (595x842 points)
- Proper filename with job title and version number
- Clean, plain text formatting

## Authorization & Security

- All routes require Supabase authentication
- Unauthorized access returns 401 status
- Users cannot access other users' data (403)
- Database RLS policies enforce data isolation at the database level

## Development

### Building for production:
```bash
npm run build
npm start
```

### Type checking:
```bash
npm run type-check
```

### Linting:
```bash
npm run lint
```

## Future Enhancements

- AI-powered resume optimization (integrate with Claude, GPT, etc.)
- Real ATS score calculation
- Job description parsing and keyword extraction
- Batch analysis for multiple job descriptions
- Resume template selection
- Export to Word format
- Cover letter customization UI
- Comparison view between versions
- Import from LinkedIn

## License

MIT

## Support

For support, please open an issue on the GitHub repository.
