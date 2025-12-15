import os
import uuid
from supabase import create_client, Client
from typing import Optional
import logging

logger = logging.getLogger("supabase_service")

class SupabaseService:
    def __init__(self, url: Optional[str] = None, key: Optional[str] = None):
        self.url = url or os.getenv("SUPABASE_URL")
        self.key = key or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
        
        if not self.url or not self.key:
            logger.warning("SUPABASE_URL or SUPABASE_SERVICE_ROLE_KEY not set")
            self.client: Optional[Client] = None
        else:
            self.client = create_client(self.url, self.key)
    
    def create_from_session_settings(self, settings: dict) -> 'SupabaseService':
        """Create service instance from session settings"""
        url = settings.get("SUPABASE_URL") or self.url
        key = settings.get("SUPABASE_SERVICE_ROLE_KEY") or self.key
        return SupabaseService(url, key)
    
    def create_storage_bucket(self, bucket_name: str) -> bool:
        """Create storage bucket if it doesn't exist"""
        if not self.client:
            logger.error("Supabase client not initialized")
            return False
        
        try:
            # Check if bucket exists
            buckets = self.client.storage.list_buckets()
            bucket_exists = any(bucket.name == bucket_name for bucket in buckets)
            
            if not bucket_exists:
                self.client.storage.create_bucket(bucket_name)
                logger.info(f"Created bucket: {bucket_name}")
            else:
                logger.info(f"Bucket {bucket_name} already exists")
            return True
        except Exception as e:
            logger.error(f"Error creating bucket {bucket_name}: {e}")
            return False
    
    def upload_file(self, bucket_name: str, file_path: str, file_content: bytes) -> Optional[str]:
        """Upload file to Supabase storage and return URL"""
        if not self.client:
            logger.error("Supabase client not initialized")
            return None
        
        try:
            file_name = f"{uuid.uuid4()}_{file_path}"
            result = self.client.storage.from_(bucket_name).upload(
                file_name, file_content
            )
            
            if result:
                public_url = self.client.storage.from_(bucket_name).get_public_url(file_name)
                return public_url
            return None
        except Exception as e:
            logger.error(f"Error uploading file: {e}")
            return None
    
    def create_analysis_record(self, analysis_data: dict) -> Optional[dict]:
        """Create analysis record in the analyses table"""
        if not self.client:
            logger.error("Supabase client not initialized")
            return None
        
        try:
            result = self.client.table("analyses").insert(analysis_data).execute()
            return result.data[0] if result.data else None
        except Exception as e:
            logger.error(f"Error creating analysis record: {e}")
            return None
    
    def get_user_analyses(self, user_id: str) -> list:
        """Get all analyses for a user"""
        if not self.client:
            logger.error("Supabase client not initialized")
            return []
        
        try:
            result = self.client.table("analyses").select("*").eq("user_id", user_id).order("created_at", desc=True).execute()
            return result.data or []
        except Exception as e:
            logger.error(f"Error fetching analyses: {e}")
            return []