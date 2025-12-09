"""Vector store module using ChromaDB."""
import os
from typing import List, Optional
from pathlib import Path

from langchain_chroma import Chroma

from config import settings
from document_processor import DocumentChunk

# Disable ChromaDB telemetry to avoid warnings
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


class VectorStoreManager:
    """Manages ChromaDB vector store."""
    
    def __init__(self):
        self.db_path = Path(settings.chroma_db_path)
        self.collection_name = "pathfinder_rules"
        self.vector_store: Optional[Chroma] = None
        self.embeddings = None
        
        # Initialize embeddings
        # Try OpenAI first if available (lazy import to avoid Pydantic v2 issues)
        if settings.enable_vector_embeddings and settings.openai_api_key:
            try:
                # Import only when needed to avoid Pydantic v2 compatibility issues
                from langchain_openai import OpenAIEmbeddings
                self.embeddings = OpenAIEmbeddings(
                    openai_api_key=settings.openai_api_key
                )
                print("Using OpenAI embeddings")
            except Exception as e:
                print(f"Failed to initialize OpenAI embeddings: {e}")
                self.embeddings = None
        
        # Always try HuggingFace embeddings if OpenAI not available or failed
        if not self.embeddings and settings.enable_vector_embeddings:
            try:
                # Try new langchain-huggingface package first (recommended)
                try:
                    from langchain_huggingface import HuggingFaceEmbeddings
                except ImportError:
                    # Fallback to deprecated langchain_community version
                    from langchain_community.embeddings import HuggingFaceEmbeddings
                
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
                if settings.openai_api_key:
                    print("Using HuggingFace embeddings (fallback)")
                else:
                    print("No OpenAI API key - Using HuggingFace embeddings")
            except ImportError as e:
                print(f"Failed to import HuggingFace embeddings: {e}")
                print("Installing required packages...")
                print("  Run: pip install sentence-transformers langchain-huggingface")
                self.embeddings = None
            except Exception as e:
                print(f"Failed to initialize HuggingFace embeddings: {e}")
                print("Note: Install sentence-transformers for embeddings: pip install sentence-transformers")
                self.embeddings = None
        
        # Final check
        if not self.embeddings and settings.enable_vector_embeddings:
            print("Warning: No embeddings available. Vector search will be disabled.")
            print("  Options:")
            print("  1. Set OPENAI_API_KEY in .env for OpenAI embeddings")
            print("  2. Install sentence-transformers: pip install sentence-transformers")
    
    def create_or_load_store(self, chunks: List[DocumentChunk], force_recreate: bool = False) -> Optional[Chroma]:
        """Create or load vector store from chunks."""
        if not self.embeddings:
            print("Warning: No embeddings available. Vector search will be disabled.")
            return None
        
        # Check if store exists and should be reused
        if not force_recreate and self.vector_store is None:
            try:
                # Try to load existing store
                if (self.db_path / "chroma.sqlite3").exists():
                    print("Loading existing vector store...")
                    self.vector_store = Chroma(
                        persist_directory=str(self.db_path),
                        embedding_function=self.embeddings,
                        collection_name=self.collection_name
                    )
                    print("Loaded existing vector store")
                    return self.vector_store
            except Exception as e:
                print(f"Failed to load existing store: {e}")
                print("Will create a new vector store...")
        
        # Create new store
        if not chunks:
            print("No chunks provided, skipping vector store creation")
            return None
        
        print(f"Creating vector store with {len(chunks)} chunks...")
        
        # Prepare documents and metadata
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"{chunk.metadata['source_name']}_{chunk.metadata['page']}_{i}" 
               for i, chunk in enumerate(chunks)]
        
        try:
            self.vector_store = Chroma.from_texts(
                texts=documents,
                embedding=self.embeddings,
                metadatas=metadatas,
                ids=ids,
                persist_directory=str(self.db_path),
                collection_name=self.collection_name
            )
            
            print("Vector store created successfully")
            return self.vector_store
        except Exception as e:
            print(f"Error creating vector store: {e}")
            return None
    
    def search(self, query: str, top_k: int = None) -> List[dict]:
        """Search for similar chunks."""
        if not self.vector_store:
            return []
        
        top_k = top_k or settings.vector_search_top_k
        
        try:
            results = self.vector_store.similarity_search_with_score(
                query,
                k=top_k
            )
            
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in results
            ]
        except Exception as e:
            print(f"Vector search error: {e}")
            return []
    
    def get_store(self) -> Optional[Chroma]:
        """Get the current vector store instance."""
        return self.vector_store
    
    def clear_store(self):
        """Clear the vector store."""
        try:
            import shutil
            if self.db_path.exists():
                shutil.rmtree(self.db_path)
                self.db_path.mkdir(parents=True, exist_ok=True)
            self.vector_store = None
            print("Vector store cleared")
        except Exception as e:
            print(f"Error clearing vector store: {e}")

