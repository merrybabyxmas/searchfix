"""Runnable local examples of the three application-specific connectors."""

from searchfix import SearchFix
from searchfix.studio.server import Catalog
from searchfix.update_model.bm25 import words


def langchain(docs):
    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    catalog = Catalog(docs)
    retriever = RunnableLambda(
        lambda q: [
            Document(page_content=d["title"], id=d["id"]) for d in catalog(q)[:100]
        ]
    )
    return SearchFix.from_langchain(retriever, documents=docs)


def llamaindex(docs):
    from llama_index.core.retrievers import BaseRetriever
    from llama_index.core.schema import NodeWithScore, TextNode

    catalog = Catalog(docs)

    class ProductRetriever(BaseRetriever):
        def _retrieve(self, query_bundle):
            return [
                NodeWithScore(node=TextNode(id_=d["id"], text=d["title"]))
                for d in catalog(query_bundle.query_str)[:100]
            ]

    return SearchFix.from_llamaindex(ProductRetriever(), documents=docs)


def provider(docs):
    terms = [set(words(d["title"])) for d in docs]

    def fetch(query):
        tokens = set(words(query))
        scores = [len(tokens & t) / max(1, len(tokens | t)) for t in terms]
        return [
            dict(docs[i], score=scores[i])
            for i in sorted(range(len(docs)), key=lambda i: -scores[i])[:100]
            if scores[i]
        ]

    return SearchFix.from_provider(fetch, documents=docs)


MODELS = {"langchain": langchain, "llamaindex": llamaindex, "provider": provider}
