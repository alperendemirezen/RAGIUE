import json
from sentence_transformers import SentenceTransformer
import chromadb
from tqdm import tqdm
import torch


class LocalEmbeddingGenerator:
    """
    Tamamen lokal, ücretsiz embedding oluşturur (Sentence-BERT)
    """

    def __init__(self, model_name='all-MiniLM-L6-v2'):
        """
        Model seçenekleri:
        - 'all-MiniLM-L6-v2': Hızlı, hafif, iyi kalite (384 dim) - ÖNERİLEN
        - 'all-mpnet-base-v2': Daha yavaş, daha iyi kalite (768 dim)
        - 'multi-qa-mpnet-base-dot-v1': Q&A için optimize (768 dim)
        """
        print(f"\n{'=' * 60}")
        print(f"LOADING SENTENCE-BERT MODEL")
        print(f"{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"Loading... (First time will download ~80-400MB)")

        # GPU var mı kontrol et
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device: {device.upper()}")

        # Model yükle
        self.model = SentenceTransformer(model_name, device=device)
        print(f"✓ Model loaded successfully!\n")

        # ChromaDB client
        self.chroma_client = chromadb.PersistentClient(path="../chroma_db")

        # Collection oluştur veya mevcut olanı al
        try:
            # Mevcut collection'ı sil (yeniden oluşturmak için)
            self.chroma_client.delete_collection(name="iue_courses")
            print("✓ Deleted existing collection")
        except:
            pass

        self.collection = self.chroma_client.create_collection(
            name="iue_courses",
            metadata={
                "description": "IEU Engineering Courses 2020-2024",
                "embedding_model": model_name
            }
        )
        print("✓ New collection created\n")

    def load_chunks(self, filename='processed_chunks.json'):
        """JSON dosyasından chunk'ları yükle"""
        print(f"Loading chunks from {filename}...")
        with open(filename, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        print(f"✓ Loaded {len(chunks)} chunks\n")
        return chunks

    def generate_embeddings_batch(self, texts):
        """Batch halinde embedding oluştur (daha hızlı)"""
        embeddings = self.model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        return embeddings

    def add_chunks_to_db(self, chunks, batch_size=100):
        """Chunk'ları batch'ler halinde ChromaDB'ye ekle"""
        print(f"Adding {len(chunks)} chunks to ChromaDB...")
        print(f"Batch size: {batch_size}")
        print(f"Cost: $0.00 (100% FREE & LOCAL!) 🎉\n")

        # Progress bar
        pbar = tqdm(total=len(chunks), desc="Generating embeddings")

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Batch için text'leri topla
            texts = [chunk['content'] for chunk in batch]

            # Batch embedding oluştur (çok daha hızlı!)
            embeddings = self.generate_embeddings_batch(texts)

            # Verileri hazırla
            ids = []
            documents = []
            metadatas = []

            for j, chunk in enumerate(batch):
                ids.append(chunk['chunk_id'])
                documents.append(chunk['content'])

                # Metadata
                meta = {
                    'department': chunk['department'],
                    'course_code': chunk['course_code'],
                    'course_name': chunk['course_name'],
                    'chunk_type': chunk['chunk_type'],
                    'ects': chunk['ects'],
                    'type': chunk['type']
                }

                if chunk['semester'] is not None:
                    meta['semester'] = chunk['semester']

                metadatas.append(meta)

            # Batch'i ChromaDB'ye ekle
            self.collection.add(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=documents,
                metadatas=metadatas
            )

            pbar.update(len(batch))

        pbar.close()
        print("\n✓ All chunks added to ChromaDB!")

    def get_collection_stats(self):
        """Collection istatistiklerini göster"""
        count = self.collection.count()
        print(f"\n{'=' * 60}")
        print(f"CHROMADB COLLECTION STATS")
        print(f"{'=' * 60}")
        print(f"Collection name: iue_courses")
        print(f"Total chunks: {count}")
        print(f"Embedding model: {self.model.get_sentence_embedding_dimension()}D Sentence-BERT")
        print(f"Storage path: ./chroma_db")
        print(f"Storage type: 100% LOCAL (no API calls)")
        print(f"{'=' * 60}\n")

    def test_query(self, query_text, n_results=5, department_filter=None):
        """Test query - semantic search"""
        print(f"\n{'=' * 60}")
        print(f"TEST QUERY: '{query_text}'")
        if department_filter:
            print(f"Filter: {department_filter}")
        print(f"{'=' * 60}\n")

        # Query embedding oluştur
        query_embedding = self.model.encode(query_text)

        # Where filter
        where_filter = None
        if department_filter:
            where_filter = {"department": department_filter}

        # Semantic search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where_filter
        )

        # Sonuçları göster
        if not results['ids'][0]:
            print("No results found!")
            return

        print(f"Top {len(results['ids'][0])} results:\n")
        for i, (doc_id, doc, meta, distance) in enumerate(zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
        ), 1):
            print(f"{i}. [{meta['course_code']}] {meta['course_name']}")
            print(f"   Department: {meta['department']}")
            print(f"   Chunk type: {meta['chunk_type']}")
            print(f"   Similarity: {1 - distance:.4f}")
            print(f"   Preview: {doc[:120]}...")
            print()


# KULLANIM
if __name__ == "__main__":
    print("=" * 60)
    print("IUE COURSE EMBEDDING GENERATOR")
    print("100% LOCAL & FREE - Sentence-BERT")
    print("=" * 60)

    try:
        # Generator oluştur
        generator = LocalEmbeddingGenerator(model_name='all-MiniLM-L6-v2')

        # Chunk'ları yükle
        chunks = generator.load_chunks('processed_chunks.json')

        # Embeddings oluştur ve ChromaDB'ye ekle
        generator.add_chunks_to_db(chunks, batch_size=100)

        # İstatistikleri göster
        generator.get_collection_stats()

        # Test queries
        print("\n" + "=" * 60)
        print("RUNNING TEST QUERIES")
        print("=" * 60)

        test_queries = [
            ("machine learning courses", None),
            ("calculus mathematics", None),
            ("programming courses", "Software Engineering"),
            ("database systems", "Computer Engineering"),
        ]

        for query, dept_filter in test_queries:
            generator.test_query(query, n_results=3, department_filter=dept_filter)

        print("\n✅ SUCCESS! Embedding generation completed!")
        print("\n📊 Summary:")
        print("   - Total chunks embedded: " + str(len(chunks)))
        print("   - Storage: ./chroma_db (local)")
        print("   - Cost: $0.00 (FREE!)")
        print("   - Model: Sentence-BERT (all-MiniLM-L6-v2)")
        print("\n🚀 Ready for RAG pipeline!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()