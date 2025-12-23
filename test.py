"""
HYBRID RAG SYSTEM - FIXED VERSION
- ChromaDB where clause fixed
- Similarity threshold lowered
"""
import chromadb
from sentence_transformers import SentenceTransformer
import requests
from typing import List, Dict
import re
from collections import defaultdict

class HybridIUECourseRAG:
    """
    Hybrid RAG: Hem semantic hem structured query desteği
    """

    def __init__(self, model_name='all-MiniLM-L6-v2', llm_model='llama3.2'):
        print("🔧 Loading Hybrid RAG System...")
        self.embedding_model = SentenceTransformer(model_name)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_collection("iue_courses")
        self.llm_model = llm_model
        self.ollama_url = "http://localhost:11434/api/generate"
        print(f"✓ Loaded! Collection size: {self.collection.count()} documents\n")

    def detect_query_type(self, question: str) -> str:
        """Query tipini tespit et"""
        question_lower = question.lower()

        # COUNTING queries
        counting_keywords = [
            'how many', 'count', 'total ects', 'highest ects',
            'number of', 'which year has', 'which semester has'
        ]
        if any(kw in question_lower for kw in counting_keywords):
            return 'counting'

        # COMPARISON queries
        comparison_keywords = [
            'which department', 'compare', 'comparison', 'vs',
            'more than', 'less than', 'emphasize', 'focus more'
        ]
        if any(kw in question_lower for kw in comparison_keywords):
            return 'comparison'

        # LISTING queries
        listing_keywords = [
            'list all', 'list courses', 'show all', 'what courses',
            'which courses', 'give me courses'
        ]
        if any(kw in question_lower for kw in listing_keywords):
            return 'listing'

        return 'semantic'

    def get_all_courses_structured(self, department_filter=None):
        """
        FIXED: ChromaDB where clause with $and operator
        """
        # Build where clause correctly
        where_clause = {"chunk_type": "overview"}

        if department_filter and department_filter != "All Departments":
            # FIXED: Use $and operator for multiple conditions
            where_clause = {
                "$and": [
                    {"chunk_type": "overview"},
                    {"department": department_filter}
                ]
            }

        # ChromaDB'den tüm overview chunk'ları al
        results = self.collection.get(
            where=where_clause,
            limit=500
        )

        courses = []
        if results['ids']:
            for i in range(len(results['ids'])):
                meta = results['metadatas'][i]
                courses.append({
                    'course_code': meta['course_code'],
                    'course_name': meta['course_name'],
                    'department': meta['department'],
                    'semester': meta.get('semester'),
                    'type': meta['type'],
                    'ects': meta['ects']
                })

        return courses

    def handle_counting_query(self, question: str, department_filter=None):
        """Counting query'leri handle et"""
        print("📊 Handling as COUNTING query")

        courses = self.get_all_courses_structured(department_filter)

        question_lower = question.lower()

        # ECTS by year/semester
        if 'ects' in question_lower and ('year' in question_lower or 'semester' in question_lower):
            if department_filter:
                mandatory_courses = [c for c in courses if c['type'] == 'Mandatory' and c['semester']]

                ects_by_semester = defaultdict(int)
                for course in mandatory_courses:
                    ects_by_semester[course['semester']] += course['ects']

                ects_by_year = defaultdict(int)
                for sem, ects in ects_by_semester.items():
                    year = ((sem - 1) // 2) + 1
                    ects_by_year[year] += ects

                answer = f"ECTS Load Analysis for {department_filter}:\n\n"
                answer += "By Year:\n"
                for year in sorted(ects_by_year.keys()):
                    answer += f"  Year {year}: {ects_by_year[year]} ECTS\n"

                answer += "\nBy Semester:\n"
                for sem in sorted(ects_by_semester.keys()):
                    answer += f"  Semester {sem}: {ects_by_semester[sem]} ECTS\n"

                highest_year = max(ects_by_year, key=ects_by_year.get)
                answer += f"\n**Highest ECTS Load: Year {highest_year} ({ects_by_year[highest_year]} ECTS)**"

                return answer, mandatory_courses

        # Elective course count
        if 'elective' in question_lower and 'how many' in question_lower:
            electives = [c for c in courses if c['type'] == 'Elective']

            if 'final year' in question_lower or 'last year' in question_lower or '4th year' in question_lower:
                electives = [c for c in electives if c['semester'] in [7, 8] if c['semester']]

            answer = f"Found {len(electives)} elective courses"
            if department_filter:
                answer += f" in {department_filter}"
            answer += ":\n\n"

            for course in electives[:20]:
                sem_info = f"Semester {course['semester']}" if course['semester'] else "Elective Pool"
                answer += f"  [{course['course_code']}] {course['course_name']} - {sem_info}, {course['ects']} ECTS\n"

            return answer, electives

        answer = f"Found {len(courses)} courses"
        if department_filter:
            answer += f" in {department_filter}"

        return answer, courses

    def handle_listing_query(self, question: str, department_filter=None):
        """Listing query'leri handle et"""
        print("📋 Handling as LISTING query")

        retrieved_docs = self.handle_semantic_query(question, department_filter)

        courses = []
        seen_codes = set()
        for doc in retrieved_docs:
            code = doc['metadata']['course_code']
            if code not in seen_codes:
                courses.append({
                    'course_code': code,
                    'course_name': doc['metadata']['course_name'],
                    'department': doc['metadata']['department'],
                    'semester': doc['metadata'].get('semester'),
                    'type': doc['metadata']['type'],
                    'ects': doc['metadata']['ects'],
                    'relevance': doc.get('rerank_score', doc['similarity'])
                })
                seen_codes.add(code)

        if not courses:
            return "No courses found matching the criteria.", []

        answer = f"Found {len(courses)} relevant courses:\n\n"
        for course in courses:
            sem_info = f"Semester {course['semester']}" if course['semester'] else "Elective"
            answer += f"[{course['course_code']}] {course['course_name']} - {course['department']}\n"
            answer += f"   {sem_info}, {course['ects']} ECTS, {course['type']}\n\n"

        return answer, courses

    def handle_semantic_query(self, question: str, department_filter=None):
        """Semantic query'leri handle et"""
        print("🔍 Handling as SEMANTIC query")

        expanded_queries = self.expand_query(question)
        results = self.retrieve_multi_query(
            expanded_queries,
            n_results=20,
            department_filter=department_filter
        )

        reranked = self.semantic_rerank(question, results, top_k=15)
        # LOWERED THRESHOLD
        filtered = [r for r in reranked if r['rerank_score'] > -0.5]

        return filtered

    def expand_query(self, query: str) -> List[str]:
        """Query expansion"""
        query_lower = query.lower()
        expanded = [query_lower]

        words = query_lower.split()
        expanded.extend(words)

        variations = {
            'signal': ['signals', 'signaling', 'signal processing'],
            'process': ['processing', 'processed'],
            'data': ['dataset', 'databases', 'data analysis'],
            'analysis': ['analyze', 'analytical'],
            'machine learning': ['ml', 'machine-learning'],
            'program': ['programming', 'programmer'],
        }

        for key, vals in variations.items():
            if key in query_lower:
                expanded.extend(vals)

        return list(set(expanded))

    def retrieve_multi_query(self, queries: List[str], n_results=10, department_filter=None):
        """Multi-query retrieval"""
        all_results = {}

        for query in queries:
            query_embedding = self.embedding_model.encode(query)

            where_filter = None
            if department_filter and department_filter != "All Departments":
                where_filter = {"department": department_filter}

            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n_results * 2,
                where=where_filter
            )

            if results['ids'][0]:
                for i in range(len(results['ids'][0])):
                    chunk_id = results['ids'][0][i]

                    if chunk_id in all_results:
                        current_sim = 1 - results['distances'][0][i]
                        if current_sim > all_results[chunk_id]['similarity']:
                            all_results[chunk_id]['similarity'] = current_sim
                    else:
                        all_results[chunk_id] = {
                            'chunk_id': chunk_id,
                            'document': results['documents'][0][i],
                            'metadata': results['metadatas'][0][i],
                            'distance': results['distances'][0][i],
                            'similarity': 1 - results['distances'][0][i],
                        }

        sorted_results = sorted(all_results.values(), key=lambda x: x['similarity'], reverse=True)
        return sorted_results[:n_results]

    def semantic_rerank(self, query: str, results: List[Dict], top_k=7):
        """Semantic re-ranking"""
        if not results:
            return []

        query_emb = self.embedding_model.encode(query, convert_to_tensor=True)

        for result in results:
            content_emb = self.embedding_model.encode(
                result['document'][:500],
                convert_to_tensor=True
            )
            similarity = float(query_emb @ content_emb)
            result['rerank_score'] = similarity

        reranked = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
        return reranked[:top_k]

    def generate_with_ollama(self, prompt: str) -> str:
        """Ollama LLM generation"""
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "top_p": 0.9,
                        "repeat_penalty": 1.2,
                        "num_predict": 600
                    }
                },
                timeout=120
            )

            if response.status_code == 200:
                return response.json()['response']
            else:
                return f"Error: Ollama returned status {response.status_code}"

        except requests.exceptions.ConnectionError:
            return "⚠️ Cannot connect to Ollama."
        except Exception as e:
            return f"Error: {str(e)}"

    def query(self, question: str, department_filter=None):
        """MAIN QUERY METHOD - Hybrid approach"""
        query_type = self.detect_query_type(question)
        print(f"🎯 Detected query type: {query_type.upper()}\n")

        if query_type == 'counting':
            answer, sources = self.handle_counting_query(question, department_filter)
            return {'answer': answer, 'sources': sources, 'query_type': query_type}

        elif query_type == 'listing':
            answer, sources = self.handle_listing_query(question, department_filter)
            return {'answer': answer, 'sources': sources, 'query_type': query_type}

        else:
            retrieved_docs = self.handle_semantic_query(question, department_filter)

            if not retrieved_docs:
                return {
                    'answer': "❌ No relevant courses found.",
                    'sources': [],
                    'query_type': query_type
                }

            context_parts = []
            for i, doc in enumerate(retrieved_docs, 1):
                meta = doc['metadata']
                sem = f"Semester {meta.get('semester')}" if meta.get('semester') else "Elective"
                context_parts.append(
                    f"SOURCE {i}:\n"
                    f"  Course: [{meta['course_code']}] {meta['course_name']}\n"
                    f"  Department: {meta['department']}\n"
                    f"  {sem}, {meta['ects']} ECTS, {meta['type']}\n"
                    f"  Content: {doc['document'][:300]}...\n"
                )

            context = "\n".join(context_parts)

            prompt = f"""You are an academic advisor for IEU Faculty of Engineering.

RULES:
1. Answer based ONLY on sources below
2. Use exact department names
3. Cite as: [CODE] Name - Department (Semester X, Y ECTS)
4. Year mapping: Year 1=Sem 1-2, Year 2=Sem 3-4, Year 3=Sem 5-6, Year 4=Sem 7-8

SOURCES:
{context}

QUESTION: {question}

ANSWER:"""

            answer = self.generate_with_ollama(prompt)

            return {
                'answer': answer,
                'sources': retrieved_docs,
                'query_type': query_type
            }


# ============================================
# TEST
# ============================================

if __name__ == "__main__":
    print("="*60)
    print("HYBRID RAG SYSTEM - TEST")
    print("="*60 + "\n")

    rag = HybridIUECourseRAG()

    test_questions = [
        ("Which courses cover signal processing topics?", None),
        ("Which academic year has the highest total ECTS load in Computer Engineering?", "Computer Engineering"),
        ("List programming-focused courses in Software Engineering", "Software Engineering"),
        ("How many elective courses are offered in the final year of Software Engineering?", "Software Engineering"),
    ]

    for question, dept_filter in test_questions:
        print("\n" + "="*60)
        print(f"❓ {question}")
        if dept_filter:
            print(f"   Filter: {dept_filter}")
        print("="*60 + "\n")

        result = rag.query(question, department_filter=dept_filter)

        print(f"\n💬 ANSWER:\n{'-'*60}")
        print(result['answer'])
        print("-"*60)

        print(f"\n📊 Query Type: {result['query_type']}")
        print(f"📚 Sources: {len(result['sources'])}")

        print("\n" + "="*60)
        input("Press Enter for next...")

    print("\n✅ ALL TESTS COMPLETED!")