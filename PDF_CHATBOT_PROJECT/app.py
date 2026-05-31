import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_groq import ChatGroq

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Smart PDF Learning Assistant",
    page_icon="📘",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

.answer-box {
    background-color: #1B4332;
    padding: 20px;
    border-radius: 12px;
    color: #D8F3DC;
    font-size: 18px;
    margin-top: 10px;
}

.summary-box {
    background-color: #14213D;
    padding: 20px;
    border-radius: 12px;
    color: white;
    font-size: 17px;
    margin-top: 10px;
}

.stTextInput > div > div > input {
    background-color: #1E1E1E;
    color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# TITLE
# ==========================================

st.title("📘 Smart PDF Learning Assistant")

st.write(
    "Upload your PDF and ask intelligent questions from the document."
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🔑 Groq API Key")

groq_api_key = st.sidebar.text_input(
    "Enter Groq API Key",
    type="password"
)

# ==========================================
# CHAT HISTORY
# ==========================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.sidebar.markdown("## 🕘 Previous Queries")

if len(st.session_state.chat_history) == 0:
    st.sidebar.info("No questions asked yet.")
else:
    for q in reversed(st.session_state.chat_history):
        st.sidebar.markdown(
            f"""
            <div style="
                background-color:#1E1E1E;
                padding:10px;
                border-radius:10px;
                margin-bottom:10px;
                color:white;
            ">
            {q}
            </div>
            """,
            unsafe_allow_html=True
        )

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "📂 Upload PDF",
    type="pdf"
)

# ==========================================
# MAIN APP
# ==========================================

if uploaded_file is not None:

    if groq_api_key == "":
        st.warning("⚠ Please enter Groq API Key in sidebar.")
        st.stop()

    # ==========================================
    # SAVE PDF TEMPORARILY
    # ==========================================

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    # ==========================================
    # LOAD PDF
    # ==========================================

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # ==========================================
    # LOAD AI MODEL
    # ==========================================

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile"
    )

    # ==========================================
    # PDF SUMMARY
    # ==========================================

    st.subheader("📄 PDF Summary")

    summary_text = ""

    for doc in documents[:8]:
        summary_text += doc.page_content + "\n"

    summary_text = summary_text[:6000]

    summary_prompt = f"""
    You are an advanced AI PDF summarizer.

    Create a professional summary of this PDF.

    Requirements:
    - Explain clearly
    - Include important topics
    - Use simple language
    - Make it easy to understand
    - Avoid unnecessary text

    PDF Content:
    {summary_text}

    Professional Summary:
    """

    summary_response = llm.invoke(summary_prompt)

    final_summary = summary_response.content

    st.markdown(
        f"""
        <div class="summary-box">
        {final_summary}
        </div>
        """,
        unsafe_allow_html=True
    )

    # ==========================================
    # SPLIT DOCUMENTS
    # ==========================================

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300
    )

    split_docs = splitter.split_documents(documents)

    # ==========================================
    # EMBEDDINGS
    # ==========================================

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ==========================================
    # VECTOR DATABASE
    # ==========================================

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 6}
    )

    # ==========================================
    # QUESTION INPUT
    # ==========================================

    query = st.text_input(
        "💬 Ask question from PDF"
    )

    # ==========================================
    # QUESTION ANSWERING
    # ==========================================

    if query:
        st.session_state.chat_history.append(query)

        try:

            relevant_docs = retriever.invoke(query)

            context = ""

            page_numbers = []

            for doc in relevant_docs:

                context += doc.page_content + "\n\n"

                if "page" in doc.metadata:
                    page_numbers.append(
                        str(doc.metadata["page"] + 1)
                    )

            pages = ", ".join(sorted(set(page_numbers)))

            # ==========================================
            # PROMPT
            # ==========================================

            prompt = f"""
            You are an advanced AI PDF assistant.

            Your task:
            - Read the PDF content carefully
            - Answer the user's question clearly
            - Explain in simple language
            - Give detailed answers
            - Use only PDF content
            - If answer partially exists, explain properly
            - Only say "Answer not found in PDF"
              if information is completely missing

            PDF Content:
            {context}

            User Question:
            {query}

            Helpful Answer:
            """

            # ==========================================
            # GENERATE ANSWER
            # ==========================================

            response = llm.invoke(prompt)

            answer = response.content

            # ==========================================
            # DISPLAY ANSWER
            # ==========================================

            st.subheader("📌 AI Answer")

            st.write(f"📄 Answer found on Page(s): {pages}")

            st.markdown(
                f"""
                <div class="answer-box">
                {answer}
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")