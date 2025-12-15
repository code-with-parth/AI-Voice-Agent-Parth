from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

class ResumeAnalysisRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    job_title: str = Field(..., description="Target job title")
    job_description: str = Field(..., min_length=50, description="Job description text")

class ResumeAnalysisResponse(BaseModel):
    success: bool
    message: str
    analysis_id: Optional[str] = None
    data: Optional[Dict[str, Any]] = None

class AnalysisRecord(BaseModel):
    id: Optional[str] = None
    user_id: str
    job_title: str
    ats_score: Optional[float] = None
    insights: Optional[Dict[str, Any]] = None
    optimized_resume: Optional[str] = None
    cover_letter: Optional[str] = None
    resume_file_url: Optional[str] = None
    created_at: Optional[datetime] = None

class AnalysisListResponse(BaseModel):
    analyses: List[AnalysisRecord]
    total: int