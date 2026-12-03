class VectorMemory:
    """
    Skeleton for persistent semantic conversation memory.

    Planned implementation:
    - Generate embeddings using Ollama's nomic-embed-text model.
    - Store memories in a persistent ChromaDB collection.
    - Retrieve the top 3 relevant memories.
    """

    def __init__(
        self,
        collection_name="conversation_memories",
        persist_directory="data/vector_db"
    ):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # TODO 1: Initialize the ChromaDB persistent client.
        # TODO 2: Create or connect to the memory collection.
        # TODO 3: Configure the Ollama embedding model.

    def add_memory(self, memory_id, content, metadata=None):
        """Store a memory with a unique ID and optional metadata."""
        # TODO: Generate an embedding for the memory.
        # TODO: Store the ID, content, embedding and metadata in ChromaDB.
        raise NotImplementedError("Memory storage is not implemented yet.")

    def search_memories(self, query, top_k=3):
        """Retrieve the most relevant memories for a query."""
        # TODO: Generate an embedding for the query.
        # TODO: Search ChromaDB using semantic similarity.
        # TODO: Return the top-k relevant memories.
        raise NotImplementedError("Memory retrieval is not implemented yet.")

    def delete_memory(self, memory_id):
        """Delete a stored memory using its unique ID."""
        # TODO: Delete the specified memory from ChromaDB.
        raise NotImplementedError("Memory deletion is not implemented yet.")

    def clear(self):
        """Remove all stored memories."""
        # TODO: Clear the memory collection safely.
        raise NotImplementedError("Memory clearing is not implemented yet.")
