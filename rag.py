"""
RAG (Retrieval-Augmented Generation) Module
Handles vector search and LLM generation with Mistral via Ollama
"""

import json
import logging
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import requests

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RAGEngine:
    """Handles retrieval from FAISS and generation with Mistral"""
    
    def __init__(self, 
                 embedding_model: str = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
                 ollama_url: str = "http://localhost:11435"):
        """Initialize RAG engine with embedding model and Ollama endpoint"""
        logger.info("Initializing RAG engine")
        
        # Load embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.ollama_url = ollama_url
        
        # Load FAISS index and metadata
        self.vector_store_path = Path("vector_store")
        self.index = None
        self.chunks = None
        self._load_index_and_metadata()
        
    def _load_index_and_metadata(self) -> None:
        """Load FAISS index and chunk metadata"""
        index_path = self.vector_store_path / "faiss.index"
        metadata_path = self.vector_store_path / "chunks.json"
        
        if not index_path.exists() or not metadata_path.exists():
            logger.error("FAISS index or metadata not found. Run embed.py first.")
            raise FileNotFoundError("Vector store not initialized. Process PDFs first.")
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
        
        # Load chunks
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            self.chunks = metadata.get("chunks", [])
        
        logger.info(f"Loaded {len(self.chunks)} text chunks")
    
    def search_similar_chunks(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Search for similar chunks using FAISS"""
        logger.info(f"Searching for top {top_k} chunks for query: {query[:50]}...")
        
        # Embed query
        query_embedding = self.embedding_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        # Search in FAISS
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Get chunks and scores
        results = []
        for idx, score in zip(indices[0], distances[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        logger.info(f"Found {len(results)} relevant chunks")
        return results
    
    def format_prompt(self, query: str, context_chunks: List[str]) -> str:
        """Format prompt for Mistral with context and query"""
        context = "\n\n".join([f"Context {i+1}:\n{chunk}" for i, chunk in enumerate(context_chunks)])
        
        prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question.
If the answer cannot be found in the context, say so honestly.

Context:
{context}

User Question: {query}

Answer:"""
        
        return prompt
    
    def generate_response(self, prompt: str) -> str:
        """Generate response using Mistral via Ollama"""
        logger.info("Generating response with Mistral-7B")
        
        try:
            # Prepare request to Ollama
            data = {
                "model": "mistral",
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": 500
                }
            }
            
            # Make request to Ollama
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json=data,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("response", "")
                logger.info("Successfully generated response")
                return generated_text
            else:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return "I'm sorry, I encountered an error generating a response."
                
        except requests.exceptions.ConnectionError:
            logger.error("Failed to connect to Ollama. Make sure Ollama is running.")
            return "Service temporarily unavailable. Please ensure Ollama is running."
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return "I encountered an error while processing your request."
    
    def query(self, user_query: str, top_k: int = 3) -> Dict[str, any]:
        """Main RAG pipeline: search + generate"""
        logger.info(f"Processing query: {user_query}")
        
        # Search for relevant chunks
        search_results = self.search_similar_chunks(user_query, top_k)
        
        # Extract just the chunk texts
        context_chunks = [chunk for chunk, score in search_results]
        
        # Format prompt
        prompt = self.format_prompt(user_query, context_chunks)
        
        # Generate response
        response = self.generate_response(prompt)
        
        # Prepare result
        result = {
            "query": user_query,
            "response": response,
            "sources": [
                {"chunk": chunk, "score": score} 
                for chunk, score in search_results
            ]
        }
        
        return result
    
    def health_check(self) -> Dict[str, any]:
        """Check if all components are working"""
        status = {
            "embedding_model": "loaded" if self.embedding_model else "not loaded",
            "faiss_index": f"{self.index.ntotal} vectors" if self.index else "not loaded",
            "chunks": f"{len(self.chunks)} chunks" if self.chunks else "not loaded",
            "ollama": "unknown"
        }
        
        # Check Ollama
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                mistral_available = any("mistral" in model.get("name", "") for model in models)
                status["ollama"] = "connected" if mistral_available else "mistral not found"
            else:
                status["ollama"] = "error"
        except:
            status["ollama"] = "not connected"
        
        return status


def test_rag():
    """Test function for RAG engine"""
    print("\n" + "="*50)
    print("TESTING RAG ENGINE")
    print("="*50)
    
    # Initialize RAG
    rag = RAGEngine()
    
    # Health check
    print("\nHealth Check:")
    health = rag.health_check()
    for component, status in health.items():
        print(f"  {component}: {status}")
    
    # Test query
    test_query = "What is the main topic of this document?"
    print(f"\nTest Query: {test_query}")
    
    result = rag.query(test_query)
    
    print(f"\nResponse: {result['response']}")
    print(f"\nSources used: {len(result['sources'])}")
    for i, source in enumerate(result['sources']):
        print(f"\n  Source {i+1} (score: {source['score']:.3f}):")
        print(f"  {source['chunk'][:100]}...")


if __name__ == "__main__":
    test_rag()