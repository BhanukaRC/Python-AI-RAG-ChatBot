"""Document processing module for loading and chunking PDFs."""
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import settings


# Global variable to track if vector store was created (for cache)
_vector_store_created = False


class DocumentChunk:
    """Represents a chunk of text with metadata."""
    def __init__(
        self,
        content: str,
        source: str,
        source_name: str,
        page: int,
        priority: int
    ):
        self.content = content
        self.metadata = {
            "source": source,
            "source_name": source_name,
            "page": page,
            "priority": priority
        }
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "content": self.content,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "DocumentChunk":
        """Create from dictionary."""
        return cls(
            content=data["content"],
            source=data["metadata"]["source"],
            source_name=data["metadata"]["source_name"],
            page=data["metadata"]["page"],
            priority=data["metadata"]["priority"]
        )


class DocumentProcessor:
    """Handles PDF loading, chunking, and caching."""
    
    def __init__(self):
        self.cache_path = Path(settings.cache_dir) / "pdf_cache.json"
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", " "]
        )
    
    def get_document_priority(self, filename: str) -> int:
        """Determine priority for document processing."""
        name = filename.lower()
        if "core" in name or "basic" in name:
            return 10
        if "advanced" in name or "rule" in name:
            return 7
        if "optional" in name or "variant" in name:
            return 5
        if "adventure" in name or "fans" in name:
            return 3
        return 6
    
    def get_pdf_files(self) -> List[Path]:
        """Get all PDF files from resources directory."""
        resources_path = Path(settings.resources_dir)
        if not resources_path.exists():
            return []
        
        return list(resources_path.glob("*.pdf"))
    
    def get_file_hash(self, file_path: Path) -> str:
        """Get hash of file for cache validation (legacy support)."""
        with open(file_path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def load_cache(self) -> Optional[Dict]:
        """Load cache from disk."""
        if not self.cache_path.exists():
            return None
        
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            
            # Validate cache structure (match Node.js format)
            if not isinstance(cache.get("documents"), list):
                print("Cache format invalid: missing or invalid documents array")
                return None
            
            # Support both formats: chunks as strings or as objects
            chunks = cache.get("chunks", [])
            chunks_with_metadata = cache.get("chunksWithMetadata", cache.get("chunks", []))
            
            if not isinstance(chunks, list) or not isinstance(chunks_with_metadata, list):
                print("Cache format invalid: missing or invalid chunks arrays")
                return None
            
            print(f"Loaded cache: {len(chunks_with_metadata)} chunks from {len(cache['documents'])} documents")
            return cache
        except Exception as e:
            print(f"Failed to load cache: {e}")
            return None
    
    def save_cache(self, documents: List[Dict], chunks: List[DocumentChunk], has_vector_store: bool = False):
        """Save cache to disk (matching Node.js format)."""
        try:
            # Match Node.js cache structure:
            # - chunks: array of strings (plain content)
            # - chunksWithMetadata: array of objects (with metadata)
            cache_data = {
                "documents": documents,
                "chunks": [chunk.content for chunk in chunks],  # Plain strings
                "chunksWithMetadata": [chunk.to_dict() for chunk in chunks],  # With metadata
                "totalChunks": len(chunks),
                "timestamp": datetime.now().isoformat(),
                "hasVectorStore": has_vector_store
            }
            
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, indent=2, ensure_ascii=False)
            
            print(f"Cache saved: {len(chunks)} chunks from {len(documents)} documents")
        except Exception as e:
            print(f"Failed to save cache: {e}")
    
    def process_pdf(self, pdf_path: Path, use_cache: bool = True) -> Tuple[List[DocumentChunk], bool]:
        """Process a single PDF file."""
        filename = pdf_path.name
        source_name = pdf_path.stem
        priority = self.get_document_priority(filename)
        
        # Check cache if enabled (matching Node.js validation logic)
        if use_cache:
            cache = self.load_cache()
            if cache:
                # Check if this document is in cache and unchanged
                cached_doc = next(
                    (d for d in cache["documents"] if d["filename"] == filename),
                    None
                )
                
                if cached_doc:
                    try:
                        # Match Node.js: check size and lastModified (not just hash)
                        current_stats = pdf_path.stat()
                        current_size = current_stats.st_size
                        current_modified = datetime.fromtimestamp(current_stats.st_mtime).isoformat()
                        
                        # Support both old format (hash) and new format (size + lastModified)
                        cached_size = cached_doc.get("size")
                        cached_modified = cached_doc.get("lastModified") or cached_doc.get("last_modified")
                        
                        # If cache has hash but not size/modified, use hash as fallback
                        if cached_size is None and cached_modified is None:
                            current_hash = self.get_file_hash(pdf_path)
                            if cached_doc.get("hash") == current_hash:
                                # Use cached chunks
                                chunks_with_metadata = cache.get("chunksWithMetadata", cache.get("chunks", []))
                                cached_chunks = [
                                    DocumentChunk.from_dict(c) if isinstance(c, dict) else DocumentChunk.from_dict({"content": c, "metadata": {}})
                                    for c in chunks_with_metadata
                                    if (isinstance(c, dict) and c.get("metadata", {}).get("source_name") == source_name) or
                                       (isinstance(c, str) and source_name in c)  # Fallback for old format
                                ]
                                if cached_chunks:
                                    print(f"Using cached data for {filename} (hash match)")
                                    return cached_chunks, True
                        # New format: check size and lastModified
                        elif cached_size == current_size and cached_modified == current_modified:
                            # Use cached chunks
                            chunks_with_metadata = cache.get("chunksWithMetadata", cache.get("chunks", []))
                            cached_chunks = [
                                DocumentChunk.from_dict(c) if isinstance(c, dict) else DocumentChunk.from_dict({"content": c, "metadata": {}})
                                for c in chunks_with_metadata
                                if isinstance(c, dict) and c.get("metadata", {}).get("source_name") == source_name
                            ]
                            if cached_chunks:
                                print(f"Using cached data for {filename} (size and timestamp match)")
                                return cached_chunks, True
                        else:
                            print(f"Cache invalid for {filename}: size or timestamp changed")
                    except Exception as e:
                        print(f"Error checking cache for {filename}: {e}")
                        # Continue to process PDF
        
        # Load and process PDF page-by-page (avoids loading entire PDF into memory)
        print(f"Loading {filename}...")
        try:
            reader = PdfReader(str(pdf_path))
            total_pages = len(reader.pages)
            
            chunks = []
            for i in range(total_pages):
                # Extract text from current page only
                page = reader.pages[i]
                page_text = page.extract_text()
                
                if page_text and len(page_text.strip()) > 10:
                    # Split the page content into chunks
                    page_chunks = self.splitter.split_text(page_text)
                    
                    for chunk_text in page_chunks:
                        chunk = DocumentChunk(
                            content=chunk_text,
                            source=str(pdf_path),
                            source_name=source_name,
                            page=i + 1,
                            priority=priority
                        )
                        chunks.append(chunk)
                
                # Progress update every 50 pages or at the end
                if (i + 1) % 50 == 0 or (i + 1) == total_pages:
                    print(f"Processed page {i + 1} of {total_pages}")
                
            print(f"Processed {filename}: {len(chunks)} chunks from {total_pages} pages")
            return chunks, False
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            return [], False
    
    def process_all_pdfs(self) -> List[DocumentChunk]:
        """Process all PDFs in resources directory (matching Node.js logic)."""
        pdf_files = self.get_pdf_files()
        
        if not pdf_files:
            print("No PDF files found in resources directory")
            return []
        
        print(f"Found {len(pdf_files)} PDF files to process")
        
        all_chunks = []
        document_info = []
        cache = self.load_cache()
        
        # Get current filenames
        current_filenames = {pdf.name for pdf in pdf_files}
        
        # Check for new/removed documents (matching Node.js logic)
        if cache:
            cached_filenames = {d["filename"] for d in cache["documents"]}
            new_docs = current_filenames - cached_filenames
            removed_docs = cached_filenames - current_filenames
            
            if new_docs:
                print(f"New documents found: {', '.join(new_docs)}")
            if removed_docs:
                print(f"Removed documents: {', '.join(removed_docs)}")
                # Remove from cache
                cache["documents"] = [d for d in cache["documents"] if d["filename"] not in removed_docs]
        
        # Process each PDF
        for pdf_path in pdf_files:
            chunks, from_cache = self.process_pdf(pdf_path, use_cache=True)
            all_chunks.extend(chunks)
            
            # Collect document info for cache (matching Node.js format)
            if not from_cache:
                try:
                    stats = pdf_path.stat()
                    try:
                        reader = PdfReader(str(pdf_path))
                        page_count = len(reader.pages)
                    except:
                        page_count = 0
                    
                    document_info.append({
                        "path": str(pdf_path),
                        "filename": pdf_path.name,
                        "size": stats.st_size,
                        "pageCount": page_count,
                        "created": datetime.fromtimestamp(stats.st_ctime).isoformat(),
                        "lastModified": datetime.fromtimestamp(stats.st_mtime).isoformat(),
                        "priority": self.get_document_priority(pdf_path.name)
                    })
                except Exception as e:
                    print(f"Failed to process document info for {pdf_path.name}: {e}")
                    # Fallback
                    document_info.append({
                        "path": str(pdf_path),
                        "filename": pdf_path.name,
                        "size": 0,
                        "pageCount": 0,
                        "created": datetime.now().isoformat(),
                        "lastModified": datetime.now().isoformat(),
                        "priority": 1
                    })
        
        # Update cache with all document info (merge with existing)
        if document_info or cache:
            if cache:
                # Merge: keep existing docs that weren't reprocessed, add/update new ones
                existing_docs = {d["filename"]: d for d in cache["documents"]}
                for doc_info in document_info:
                    existing_docs[doc_info["filename"]] = doc_info
                document_info = list(existing_docs.values())
            
            # Get has_vector_store from global or cache
            has_vector_store = cache.get("hasVectorStore", False) if cache else False
            
            # Save cache
            self.save_cache(document_info, all_chunks, has_vector_store=has_vector_store)
        
        print(f"Total chunks processed: {len(all_chunks)}")
        return all_chunks

