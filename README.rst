Firestore for LangChain
=======================

|preview| |pypi| |versions|

- `Client Library Documentation`_
- `Product Documentation`_

.. |preview| image:: https://img.shields.io/badge/support-preview-orange.svg
   :target: https://cloud.google.com/products#product-launch-stages
.. |pypi| image:: https://img.shields.io/pypi/v/langchain-google-firestore.svg
   :target: https://pypi.org/project/langchain-google-firestore/
.. |versions| image:: https://img.shields.io/pypi/pyversions/langchain-google-firestore.svg
   :target: https://pypi.org/project/langchain-google-firestore/
.. _Client Library Documentation: https://cloud.google.com/python/docs/reference/langchain-google-firestore/latest
.. _Product Documentation: https://cloud.google.com/firestore

Quick Start
-----------

In order to use this library, you first need to go through the following
steps:

1. `Select or create a Cloud Platform project.`_
2. `Enable billing for your project.`_
3. `Enable the Google Cloud Firestore API.`_
4. `Setup Authentication.`_

.. _Select or create a Cloud Platform project.: https://console.cloud.google.com/project
.. _Enable billing for your project.: https://cloud.google.com/billing/docs/how-to/modify-project#enable_billing_for_a_project
.. _Enable the Google Cloud Firestore API.: https://console.cloud.google.com/flows/enableapi?apiid=firestore.googleapis.com
.. _Setup Authentication.: https://googleapis.dev/python/google-api-core/latest/auth.html

Installation
~~~~~~~~~~~~

Install this library in a `virtualenv`_ using pip. `virtualenv`_ is a tool to create isolated Python environments. The basic problem it addresses is
one of dependencies and versions, and indirectly permissions.

With `virtualenv`_, it’s possible to install this library without needing system install permissions, and without clashing with the installed system dependencies.

.. _`virtualenv`: https://virtualenv.pypa.io/en/latest/

Supported Python Versions
^^^^^^^^^^^^^^^^^^^^^^^^^

Python >= 3.10

Mac/Linux
^^^^^^^^^

.. code-block:: console

   pip install virtualenv
   virtualenv <your-env>
   source <your-env>/bin/activate
   <your-env>/bin/pip install langchain-google-firestore

Windows
^^^^^^^

.. code-block:: console

   pip install virtualenv
   virtualenv <your-env>
   <your-env>\Scripts\activate
   <your-env>\Scripts\pip.exe install langchain-google-firestore

Vector Store Usage
~~~~~~~~~~~~~~~~~~~

Use a vector store to store embedded data and perform vector search.

.. code-block:: python
    
    from langchain_google_firestore import FirestoreVectorStore
    from langchain_google_vertexai import VertexAIEmbeddings


    embedding = VertexAIEmbeddings(model_name="textembedding-gecko@003")
    store = FirestoreVectorStore(
        collection="VectorStore",
        embedding=embedding
    )

See the full `Vector Store`_ tutorial.

.. _`Vector Store`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/vectorstores.ipynb

Document Loader Usage
~~~~~~~~~~~~~~~~~~~~~

Use a document loader to load data as LangChain ``Document``\ s.

.. code-block:: python

    from langchain_google_firestore import FirestoreLoader

    loader = FirestoreLoader("Collection")
    docs = loader.lazy_load()

See the full `Document Loader`_ tutorial.

.. _`Document Loader`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/document_loader.ipynb

Chat Message History Usage
~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``ChatMessageHistory`` to store messages and provide conversation
history to LLMs.

.. code:: python
    
    from langchain_google_firestore import FirestoreChatMessageHistory

    history = FirestoreChatMessageHistory(
        session_id="my-session-id",
        collection="HistoryMessages"
    )

See the full `Chat Message History`_ tutorial.

.. _`Chat Message History`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/chat_message_history.ipynb

LangGraph Checkpointer Usage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Install the optional ``langgraph`` extra to persist LangGraph thread state in
Firestore. The extra installs ``langgraph-checkpoint``; install ``langgraph``
alongside it when compiling a graph:

.. code-block:: console

   pip install langgraph "langchain-google-firestore[langgraph]"

.. code-block:: python

    from operator import add
    from typing import Annotated, TypedDict

    from langgraph.graph import END, START, StateGraph

    from langchain_google_firestore import FirestoreCheckpointSaver

    class State(TypedDict):
        messages: Annotated[list[str], add]

    def echo(state: State) -> dict[str, list[str]]:
        return {"messages": [f"echo: {state['messages'][-1]}"]}

    builder = StateGraph(State)
    builder.add_node("echo", echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)

    with FirestoreCheckpointSaver(collection="LangGraphCheckpoints") as checkpointer:
        graph = builder.compile(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": "thread-1"}}
        print(graph.invoke({"messages": ["hi"]}, config))

Pass ``client=`` (a ``firestore.Client``) and/or ``async_client=`` (a
``firestore.AsyncClient``) to choose the project and database. Without them the
checkpointer creates default clients on first use, and ``close()`` /
``aclose()``, or a ``with`` / ``async with`` block, close those again.

See the full `LangGraph Checkpointer`_ tutorial and the
`LangGraph Checkpointer Data Model`_ guide for the documents it writes, the
Firestore calls behind each method, and what is not implemented.

.. _`LangGraph Checkpointer`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/langgraph_checkpoint.ipynb
.. _`LangGraph Checkpointer Data Model`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/langgraph_checkpoint_data_model.md

LangGraph Store Usage
~~~~~~~~~~~~~~~~~~~~~

The same ``langgraph`` extra provides ``FirestoreStore``, a LangGraph store for
memory that is shared across threads. Items are plain Firestore documents.

.. code-block:: python

    from langchain_google_firestore import FirestoreStore

    store = FirestoreStore(collection="LangGraphStore")
    store.put(("memories", "user-1"), "food", {"text": "likes pizza"})
    item = store.get(("memories", "user-1"), "food")
    # graph = builder.compile(checkpointer=checkpointer, store=store)

Pass ``index=`` to search by meaning. Firestore then needs a vector index on the
``LangGraphStoreVectors`` collection.

.. code-block:: python

    store = FirestoreStore(
        index={"dims": 768, "embed": embeddings, "fields": ["text"]},
        ttl={"default_ttl": 60 * 24 * 30, "omit_expired": True},
    )
    store.search(("memories", "user-1"), query="what does the user eat?")

Like the checkpointer, a store that creates its own clients closes them with
``close()`` / ``aclose()``, or at the end of a ``with`` / ``async with`` block.

See the full `LangGraph Store`_ tutorial and the
`LangGraph Store Data Model`_ guide for the documents it writes, the index and
TTL policy to create, and how it differs from other stores.

.. _`LangGraph Store`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/langgraph_store.ipynb
.. _`LangGraph Store Data Model`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/docs/langgraph_store_data_model.md

Contributions
~~~~~~~~~~~~~

Contributions to this library are always welcome and highly encouraged.

See `CONTRIBUTING`_ for more information how to get started.

Please note that this project is released with a Contributor Code of Conduct. By participating in
this project you agree to abide by its terms. See `Code of Conduct`_ for more
information.

.. _`CONTRIBUTING`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/CONTRIBUTING.md
.. _`Code of Conduct`: https://github.com/googleapis/langchain-google-firestore-python/blob/main/CODE_OF_CONDUCT.md


License
-------

Apache 2.0 - See
`LICENSE <https://github.com/googleapis/langchain-google-firestore-python/blob/main/LICENSE>`_
for more information.

Disclaimer
----------

This is not an officially supported Google product.

