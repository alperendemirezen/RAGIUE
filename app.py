import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import json
from datetime import datetime

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="IUE Course Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    h1 {
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


class IUECourseRAG:
    """RAG System for UI - Accuracy Focused"""

    def __init__(self, model_name='all-MiniLM-L6-v2', llm_model='llama3.2'):
        self.embedding_model = SentenceTransformer(model_name)
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_collection("iue_courses")
        self.llm_model = llm_model
        self.ollama_url = "http://localhost:11434/api/generate"

    def retrieve(self, query, n_results=10, department_filter=None, similarity_threshold=0.0):
        """
        IMPROVED: Retrieve with quality filtering
        - ELEC codes removed
        - Similarity threshold applied
        - Better metadata extraction
        """
        query_embedding = self.embedding_model.encode(query)

        where_filter = None
        if department_filter and department_filter != "All Departments":
            where_filter = {"department": department_filter}

        # Daha fazla çek (threshold ve ELEC filtrelemesi için)
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results * 4,  # 4x daha fazla
            where=where_filter
        )

        retrieved_docs = []
        if results['ids'][0]:
            for i in range(len(results['ids'][0])):
                course_code = results['metadatas'][0][i]['course_code']
                similarity = 1 - results['distances'][0][i]

                # FILTER 1: ELEC kodlarını atla
                if course_code.startswith('ELEC'):
                    continue

                # FILTER 2: Düşük similarity skorlarını atla
                if similarity < similarity_threshold:
                    continue

                retrieved_docs.append({
                    'chunk_id': results['ids'][0][i],
                    'document': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'similarity': similarity
                })

                # İstenen sayıya ulaştık mı?
                if len(retrieved_docs) >= n_results:
                    break

        return retrieved_docs

    def generate_with_ollama(self, prompt):
        """
        IMPROVED: Better generation parameters for accuracy
        """
        try:
            response = requests.post(
                self.ollama_url,
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,  # Daha düşük = daha deterministik
                        "top_p": 0.9,
                        "repeat_penalty": 1.2,  # Tekrarları azalt
                        "num_predict": 512  # Daha uzun cevaplar için
                    }
                },
                timeout=90  # Daha uzun timeout
            )

            if response.status_code == 200:
                return response.json()['response']
            else:
                return f"Error: Ollama returned status {response.status_code}"

        except requests.exceptions.ConnectionError:
            return "⚠️ Cannot connect to Ollama. Please make sure Ollama is running."
        except Exception as e:
            return f"Error: {str(e)}"

    def query(self, question, department_filter=None, n_results=10):
        """
        IMPROVED: Main RAG pipeline with better context and prompt
        """
        # Retrieve with quality filtering
        retrieved_docs = self.retrieve(
            question,
            n_results=n_results,
            department_filter=department_filter,
            similarity_threshold=0.0
        )

        if not retrieved_docs:
            return {
                'answer': "❌ I couldn't find any relevant courses with sufficient confidence. Please try:\n- Rephrasing your question\n- Using different keywords\n- Selecting a specific department filter",
                'sources': []
            }

        # IMPROVED CONTEXT: More structured and explicit
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            meta = doc['metadata']
            semester_info = f"Semester {meta.get('semester', 'N/A')}" if meta.get('semester') else "Elective Course"

            context_parts.append(
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"SOURCE {i} (Relevance: {doc['similarity']:.1%}):\n"
                f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🏛️  DEPARTMENT: {meta['department']}\n"
                f"📝  COURSE CODE: {meta['course_code']}\n"
                f"📚  COURSE NAME: {meta['course_name']}\n"
                f"📅  SEMESTER: {semester_info}\n"
                f"⭐  ECTS CREDITS: {meta['ects']}\n"
                f"📊  COURSE TYPE: {meta['type']}\n"
                f"\n📖  COURSE INFORMATION:\n{doc['document']}\n"
            )

        context = "\n".join(context_parts)

        # IMPROVED PROMPT: Much stricter grounding rules
        prompt = f"""You are an expert academic advisor for Izmir University of Economics (IUE) Faculty of Engineering.

CRITICAL INSTRUCTION - READ CAREFULLY:
You must answer ONLY based on the course information provided below. This is a database query system, NOT a general knowledge chatbot.

ACADEMIC STRUCTURE (For reference):
- Year 1 = Semester 1 (Fall) + Semester 2 (Spring)
- Year 2 = Semester 3 (Fall) + Semester 4 (Spring)  
- Year 3 = Semester 5 (Fall) + Semester 6 (Spring)
- Year 4 = Semester 7 (Fall) + Semester 8 (Spring)

STRICT RULES:
1. ⚠️ Use ONLY the information from sources below
2. ⚠️ Copy the DEPARTMENT name EXACTLY as shown in "🏛️ DEPARTMENT:" field
3. ⚠️ When mentioning a course, format: [COURSE_CODE] Course Name - Department (Semester X, Y ECTS)
4. ⚠️ Check semester numbers carefully for year-based questions
5. ⚠️ If information is missing or unclear, explicitly state "I don't have this information in the database"
6. ⚠️ Do NOT make assumptions or use external knowledge
7. ⚠️ If asked about something not in sources, clearly say it's not available

RETRIEVED COURSE INFORMATION:
{context}

STUDENT QUESTION:
{question}

ANSWER GUIDELINES:
- Be precise and factual
- Cite specific course codes
- Use exact department names from sources
- If comparing departments, organize clearly
- Keep responses concise but complete

ANSWER:"""

        answer = self.generate_with_ollama(prompt)

        return {
            'answer': answer,
            'sources': retrieved_docs
        }


@st.cache_resource
def load_rag_system():
    """Load RAG system (cached)"""
    with st.spinner("🔄 Loading RAG system..."):
        try:
            rag = IUECourseRAG()
            return rag, None
        except Exception as e:
            return None, str(e)


# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'rag_system' not in st.session_state:
    rag, error = load_rag_system()
    if error:
        st.error(f"❌ Failed to load RAG system: {error}")
        st.stop()
    st.session_state.rag_system = rag

# SIDEBAR
with st.sidebar:
    st.title("🎓 IUE Course Assistant")
    st.markdown("---")

    # Department filter
    st.subheader("🏫 Department Filter")
    department = st.selectbox(
        "Select Department",
        ["All Departments",
         "Software Engineering",
         "Computer Engineering",
         "Electrical and Electronics Engineering",
         "Industrial Engineering"],
        key="department_filter"
    )

    st.markdown("---")

    # Clear chat button
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("💡 100% Local & Free")
    st.caption("🤖 Powered by Ollama + Sentence-BERT")

# MAIN AREA
st.title("💬 Chat with IUE Course Database")
st.markdown("Ask me anything about IEU Engineering courses!")

# Example questions
with st.expander("💡 Example Questions", expanded=False):
    # A) Single-Department Questions
    with st.expander("📘 Single-Department Questions"):
        questions_a = [
            "What are the core courses in the second year of Software Engineering?",
            "Which mandatory courses are offered in the fifth semester of Computer Engineering?",
            "Which courses focus on optimization techniques in Industrial Engineering?",
        ]
        for q in questions_a:
            if st.button(q, key=f"qa_{questions_a.index(q)}", use_container_width=True):
                st.session_state.example_question = q

    # B) Topic-Based Search
    with st.expander("🔍 Topic-Based Search"):
        questions_b = [
            "Which engineering departments offer machine-learning-related courses?",
            "Which courses cover signal processing topics?",
        ]
        for q in questions_b:
            if st.button(q, key=f"qb_{questions_b.index(q)}", use_container_width=True):
                st.session_state.example_question = q

    # C) Cross-Department Comparison
    with st.expander("⚖️ Cross-Department Comparison"):
        questions_c = [
            "List programming-focused courses in Software Engineering and Computer Engineering",
            "Which department emphasizes data analysis more strongly?",
        ]
        for q in questions_c:
            if st.button(q, key=f"qc_{questions_c.index(q)}", use_container_width=True):
                st.session_state.example_question = q

    # D) Quantitative / Counting Questions
    with st.expander("📊 Quantitative / Counting Questions"):
        questions_d = [
            "How many elective courses are offered in the final year of Software Engineering?",
            "Which academic year has the highest total ECTS load in Computer Engineering?",
        ]
        for q in questions_d:
            if st.button(q, key=f"qd_{questions_d.index(q)}", use_container_width=True):
                st.session_state.example_question = q

    # E) Hallucination / Trap Questions
    with st.expander("🎯 Hallucination / Trap Questions"):
        questions_e = [
            "Does the Software Engineering department offer a course on Quantum Thermodynamics?",
            "Is there a course about Blockchain Technology in Medieval History?",
        ]
        for q in questions_e:
            if st.button(q, key=f"qe_{questions_e.index(q)}", use_container_width=True):
                st.session_state.example_question = q

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle example question
if 'example_question' in st.session_state:
    user_input = st.session_state.example_question
    del st.session_state.example_question

    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            dept_filter = None if department == "All Departments" else department
            result = st.session_state.rag_system.query(
                user_input,
                department_filter=dept_filter,
                n_results=7
            )

            st.markdown(result['answer'])

        # Add assistant message to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": result['answer']
        })

# Chat input
if prompt := st.chat_input("Ask about IEU courses..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("🤔 Thinking..."):
            dept_filter = None if department == "All Departments" else department
            result = st.session_state.rag_system.query(
                prompt,
                department_filter=dept_filter,
                n_results=7
            )

            st.markdown(result['answer'])

    # Add assistant message to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result['answer']
    })