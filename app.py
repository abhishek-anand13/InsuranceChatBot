import streamlit as st

from pdf_reader import load_pdf_text

from rag import (
    split_text,
    create_embeddings,
    create_vector_store,
    search_chunks,
    get_answer
)


st.title("Insurance Policy Chatbot")


if "messages" not in st.session_state:
    st.session_state.messages = []


text = load_pdf_text("data/inspaper.pdf")

chunks = split_text(text)

embeddings = create_embeddings(chunks)

index = create_vector_store(embeddings)


for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.write(msg["content"])


query = st.chat_input("Ask your question")


if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.write(query)


    search_query = query

    previous_user_questions = []

    for msg in st.session_state.messages:

        if msg["role"] == "user":
            previous_user_questions.append(msg["content"])


    if len(previous_user_questions) >= 2:

        previous_question = previous_user_questions[-2]

        search_query = previous_question + " " + query


    st.write("Searching policy documents...")

    results = search_chunks(search_query, index, chunks)

    st.write(results)

    st.write("Generating answer...")

    answer = get_answer(query, results)


    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):
        st.write(answer)