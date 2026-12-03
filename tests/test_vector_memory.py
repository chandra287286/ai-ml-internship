import unittest

from memory.vector_memory import VectorMemory


class TestVectorMemorySkeleton(unittest.TestCase):

    def setUp(self):
        self.memory = VectorMemory()

    def test_initialization(self):
        self.assertEqual(
            self.memory.collection_name,
            "conversation_memories"
        )
        self.assertEqual(
            self.memory.persist_directory,
            "data/vector_db"
        )

    def test_add_memory_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            self.memory.add_memory("memory_1", "I am learning Python")

    def test_search_memories_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            self.memory.search_memories("What am I learning?")

    def test_delete_memory_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            self.memory.delete_memory("memory_1")

    def test_clear_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            self.memory.clear()


if __name__ == "__main__":
    unittest.main()
