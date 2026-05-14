from dotenv import load_dotenv
import streamlit as st

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Streamlit UI
st.header("Ask_Mano :Research Paper Summarizer")

# Inputs
paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs",
        "Iot based accident Detection System"
    ]
)

style_input = st.selectbox(
    "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (Detailed Explanation)"
    ]
)

# LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile"
)

# Prompt Template
template = """
Please summarize the research paper titled "{paper_input}".

Explanation Style: {style_input}
Explanation Length: {length_input}

If mathematical concepts are present:
- Include relevant equations if needed.
- Explain them simply.

If code concepts are present:
- Include simple examples.

Make the explanation beginner-friendly and well-structured.
"""
  
prompt = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input"],
    template=template
)

# Button
if st.button("Summarize"):

    final_prompt = prompt.format(
        paper_input=paper_input,
        style_input=style_input,
        length_input=length_input
    )

    response = llm.invoke(final_prompt)

    st.write(response.content)