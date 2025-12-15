import logging
from typing import Optional
import io
import PyPDF2
import mammoth
from docx import Document

logger = logging.getLogger("file_processor")

class FileProcessorService:
    """Service for extracting text from PDF and DOCX files"""
    
    @staticmethod
    def extract_text_from_pdf(file_content: bytes) -> Optional[str]:
        """Extract text from PDF file content"""
        try:
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
            text = ""
            
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                text += page_text + "\n"
            
            logger.info(f"Extracted {len(text)} characters from PDF")
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            return None
    
    @staticmethod
    def extract_text_from_docx(file_content: bytes) -> Optional[str]:
        """Extract text from DOCX file content"""
        try:
            doc = Document(io.BytesIO(file_content))
            text = ""
            
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            logger.info(f"Extracted {len(text)} characters from DOCX")
            return text.strip()
        except Exception as e:
            logger.error(f"Error extracting text from DOCX: {e}")
            return None
    
    @staticmethod
    def extract_text(file_content: bytes, file_extension: str) -> Optional[str]:
        """Extract text based on file extension"""
        extension = file_extension.lower()
        
        if extension == "pdf":
            return FileProcessorService.extract_text_from_pdf(file_content)
        elif extension in ["docx", "doc"]:
            return FileProcessorService.extract_text_from_docx(file_content)
        else:
            logger.error(f"Unsupported file extension: {extension}")
            return None