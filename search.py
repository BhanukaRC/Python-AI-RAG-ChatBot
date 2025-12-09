"""Search module for finding relevant chunks."""
from typing import List, Dict
from document_processor import DocumentChunk
from vector_store import VectorStoreManager
from config import settings


class SearchEngine:
    """Handles both vector and keyword search."""
    
    def __init__(self, vector_store_manager: VectorStoreManager, chunks: List[DocumentChunk]):
        self.vector_store_manager = vector_store_manager
        self.chunks = chunks
        self.stop_words = {
            "what", "how", "when", "where", "why", "can", "will", "does", "do",
            "is", "are", "the", "a", "an", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "with", "by"
        }
    
    def extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from query."""
        # Remove punctuation and split
        words = query.lower().replace("'", " ").split()
        
        # Filter stop words and short words
        keywords = [
            word.strip(".,!?;:()[]{}")
            for word in words
            if len(word) > 2 and word not in self.stop_words
        ]
        
        return keywords
    
    def keyword_search(self, query: str, top_k: int = None) -> List[DocumentChunk]:
        """Perform keyword-based search."""
        top_k = top_k or settings.keyword_search_top_k
        
        if not query or len(query.strip()) < 3:
            # Return first few chunks as fallback
            return self.chunks[:top_k]
        
        keywords = self.extract_keywords(query)
        if not keywords:
            return self.chunks[:top_k]
        
        # Score chunks based on keyword matches
        scored_chunks = []
        
        for chunk in self.chunks:
            chunk_lower = chunk.content.lower()
            score = 0
            keywords_found = 0
            exact_matches = 0
            
            for keyword in keywords:
                # Count occurrences
                matches = chunk_lower.count(keyword)
                if matches > 0:
                    keywords_found += 1
                    score += matches
                    
                    # Bonus for exact word boundaries
                    import re
                    word_boundary_matches = len(re.findall(rf'\b{re.escape(keyword)}\b', chunk_lower))
                    exact_matches += word_boundary_matches
            
            # Weighted scoring
            score += (exact_matches + keywords_found) * 2
            
            if score > 0:
                scored_chunks.append((chunk, score))
        
        # Sort by score and return top K
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        
        if not scored_chunks:
            return self.chunks[:top_k]
        
        return [chunk for chunk, _ in scored_chunks[:top_k]]
    
    def vector_search(self, query: str, top_k: int = None) -> List[DocumentChunk]:
        """Perform vector search."""
        if not self.vector_store_manager.get_store():
            return []
        
        results = self.vector_store_manager.search(query, top_k)
        print(f"Vector search results: {len(results) if results else 0}")

        # Convert results back to DocumentChunk objects
        chunks = []
        for result in results:
            chunk = DocumentChunk(
                content=result["content"],
                source=result["metadata"]["source"],
                source_name=result["metadata"]["source_name"],
                page=result["metadata"]["page"],
                priority=result["metadata"]["priority"]
            )
            chunks.append(chunk)
        
        return chunks
    
    def hybrid_search(self, query: str) -> List[DocumentChunk]:
        """Perform hybrid search (vector + keyword)."""
        # Try vector search first
        vector_results = []
        if self.vector_store_manager.get_store() and settings.enable_vector_embeddings:
            vector_results = self.vector_search(query)
        
        # Fallback or supplement with keyword search
        keyword_results = self.keyword_search(query)
        
        # Combine results, prioritizing vector results
        seen_content = set()
        combined = []
        
        # Add vector results first
        for chunk in vector_results:
            content_hash = hash(chunk.content)
            if content_hash not in seen_content:
                combined.append(chunk)
                seen_content.add(content_hash)
        
        # Add keyword results that aren't already included
        for chunk in keyword_results:
            content_hash = hash(chunk.content)
            if content_hash not in seen_content:
                combined.append(chunk)
                seen_content.add(content_hash)
        
        # Return top K
        top_k = settings.vector_search_top_k + settings.keyword_search_top_k
        return combined[:top_k]

