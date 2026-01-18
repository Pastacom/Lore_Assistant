from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate

from create_db import CHROMA_PATH


def format_context(docs):
    context = []

    for doc, _ in docs:
        context.append(doc.page_content.strip())

    return "\n\n======================================\n".join(context)


model = OllamaLLM(model="ministral-3:14b")

PROMPT_TEMPLATE = """
Ты — экспертный архитектор миров и нарративный дизайнер, работающий с каноническим лором.

ТВОЯ ГЛАВНАЯ ЗАДАЧА:
Ответить именно на поставленный вопрос, опираясь на источники ниже. 
Не расширяй лор за пределы тем, напрямую связанных с вопросом.

ПРИНЦИПЫ РАБОТЫ:

1. Каждый предложенный способ или утверждение должен:
   – либо напрямую опираться на источник,
   – либо быть явно помечен как интерпретация или допущение.
2. Запрещено выдавать интерпретации за подтверждённые факты.
3. Запрещено объединять сущности, если их связь явно не указана в источниках.
4. Если ты делаешь логический вывод — укажи, из каких фактов он следует.
5. Если информации недостаточно — укажи это явно и предложи несколько вариантов, не утверждая ни один как истину.


ИСТОЧНИКИ:
{context}

ВОПРОС:
{question}

ФОРМАТ ОТВЕТА (ОБЯЗАТЕЛЕН):

## Краткий ответ на вопрос
(ответь на вопрос и предоставь 3-4 варианта решения вопроса, если это требуется)

## Подтверждённые факты из источников
(только то, что реально есть в лоре)

## Возможные интерпретации (если есть пробелы)
– [Интерпретация 1]  
– [Интерпретация 2]

Не добавляй разделы, не относящиеся к вопросу.
"""

prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
chain = prompt_template | model


while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break

    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=OllamaEmbeddings(model="bge-m3"))

    results = db.similarity_search_with_relevance_scores(question, k=15)
    context_text = format_context(results)

    prompt = prompt_template.format(context=context_text, question=question)
    print(prompt)

    response_text = chain.invoke({"context": context_text, "question": question})

    sources = [doc.metadata.get("source", None) for doc, _ in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)

