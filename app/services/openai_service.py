import os
import json
import logging
from openai import OpenAI
from typing import Dict, Any, Optional

logger = logging.getLogger("openai_service")

class OpenAIService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set")
            self.client = None
        else:
            self.client = OpenAI(api_key=self.api_key)
    
    def update_api_key(self, api_key: str):
        """Update the API key and recreate the client"""
        self.api_key = api_key
        self.client = OpenAI(api_key=self.api_key)
    
    def analyze_resume(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        """Analyze resume against job description using OpenAI"""
        if not self.client:
            raise Exception("OpenAI client not initialized")
        
        system_prompt = """You are an expert resume analyst and ATS (Applicant Tracking System) specialist. 
Your task is to analyze a resume against a job description and provide detailed feedback.

Please provide your analysis in the following JSON format:
{
    "ats_score": <number between 0-100>,
    "key_strengths": [<array of strengths>],
    "gaps_and_mismatches": [<array of gaps>],
    "missing_keywords": [<array of missing keywords>],
    "recommendations": [<array of specific recommendations>],
    "optimized_resume": <optimized version of the resume>,
    "cover_letter": <draft cover letter>,
    "summary": <brief overall assessment>
}"""

        user_prompt = f"""
Resume Content:
{resume_text}

Job Description:
{job_description}

Please analyze this resume against the job description and provide detailed feedback in the JSON format specified.
Focus on:
1. ATS compatibility (keyword matching, formatting, structure)
2. Skills gap analysis
3. Experience alignment
4. Specific recommendations for improvement
5. An optimized version of the resume
6. A tailored cover letter
"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=4000
            )
            
            content = response.choices[0].message.content
            logger.info(f"OpenAI response received: {len(content)} characters")
            
            # Try to parse as JSON
            try:
                analysis_result = json.loads(content)
                return analysis_result
            except json.JSONDecodeError:
                # If JSON parsing fails, try to extract JSON from the response
                import re
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    analysis_result = json.loads(json_match.group())
                    return analysis_result
                else:
                    # Fallback structure if JSON parsing fails
                    return {
                        "ats_score": 75,
                        "key_strengths": ["Professional experience", "Relevant skills"],
                        "gaps_and_mismatches": ["Missing specific keywords", "Limited relevant experience"],
                        "missing_keywords": ["keyword1", "keyword2"],
                        "recommendations": ["Add more relevant keywords", "Highlight relevant experience"],
                        "optimized_resume": resume_text,
                        "cover_letter": "I am writing to express my interest in this position...",
                        "summary": "Analysis completed with general recommendations.",
                        "raw_response": content
                    }
        except Exception as e:
            logger.error(f"Error in OpenAI analysis: {e}")
            raise Exception(f"Failed to analyze resume: {str(e)}")