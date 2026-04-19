import os
import chainlit as cl
from datasets import load_dataset
from dotenv import load_dotenv

from haystack import Document, Pipeline
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.builders import PromptBuilder
from haystack.components.generators.chat import HuggingFaceAPIChatGenerator
from haystack.utils import Secret

load_dotenv()
HF_TOKEN = os.environ.get("HF_TOKEN")

dataset = load_dataset("bilgeyucel/seven-wonders", split="train")
document_store = InMemoryDocumentStore()
docs = [Document(content=doc["content"]) for doc in dataset]
document_store.write_documents(docs)

retriever = InMemoryBM25Retriever(document_store=document_store, top_k=5)

prompt_template = """
<s>[INST]
Answer the question based on the given documents in detail.
If the documents don't contain the answer, say that answering is not possible.
Your answer should be thorough and detailed, up to 300 words.
Documents:
{% for doc in documents %}
{{ doc.content }}
{% endfor %}
Question: {{ query }} [/INST]
"""

prompt_builder = PromptBuilder(template=prompt_template)

generator = HuggingFaceAPIChatGenerator(
    api_type="serverless_inference_api",
    api_params={"model": "HuggingFaceH4/zephyr-7b-beta"},
    token=Secret.from_token(HF_TOKEN),
    generation_kwargs={
        "max_tokens": 500,
        "temperature": 0.2,
    }
)

generative_pipeline = Pipeline()
generative_pipeline.add_component("retriever", retriever)
generative_pipeline.add_component("prompt_builder", prompt_builder)
generative_pipeline.add_component("generator", generator)

generative_pipeline.connect("retriever.documents", "prompt_builder.documents")
generative_pipeline.connect("prompt_builder.prompt", "generator.messages")

@cl.on_message
async def main(message: cl.Message):
    query = message.content

    response = await cl.make_async(generative_pipeline.run)(
        {
            "retriever": {"query": query},
            "prompt_builder": {"query": query},
        }
    )

    replies = response.get("generator", {}).get("replies", [])
    if not replies:
        await cl.Message(author="Bot", content="Sorry, I couldn't find an answer.").send()
        return

    raw_answer = replies[0].text.strip()

    sentences = raw_answer.split("\n")
    if sentences and not sentences[-1].strip().endswith(('.', '?', '!')):
        sentences.pop()

    result = "\n".join(sentences).strip() or raw_answer

    await cl.Message(author="Bot", content=result).send()