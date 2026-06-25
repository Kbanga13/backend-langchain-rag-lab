# Planning Notes: LangChain RAG API

Complete each section before submitting. Replace every TODO with your own notes.

## 1. System Goal

- User or role: Internal platform engineers responding to live reliability incidents (checkout API errors, rollbacks, status page updates, exposed API keys, rate limits, delayed data exports).
- Business problem: Engineers need quick, accurate, company-approved guidance during incidents. A generic LLM answer could miss company-specific steps, invent procedures, or omit required notifications, which would slow down or worsen incident response.
- Approved knowledge source: The internal reliability runbook chunks loaded from `data/runbook_chunks.json` and indexed in a local Chroma vector store.
- Endpoint route: `POST /api/ask` on a Flask API.

## 2. Manual RAG Workflow Map

Name the manual RAG steps this LangChain version is organizing.

- Receive question: Flask reads the JSON body and validates the `question` field with `validate_question_payload`.
- Retrieve context: `retrieve_context` runs `similarity_search_with_score` against the Chroma vector store to get the top-k scored runbook chunks.
- Build prompt: `build_rag_prompt` returns a `ChatPromptTemplate` with `{context}` and `{question}` placeholders, plus a system prompt that restricts the model to approved context.
- Call model: `ChatOllama` (configured by `build_chat_model`) is invoked as part of the LangChain runnable sequence.
- Parse or format output: `StrOutputParser` converts the model message into a plain string; `format_context` and `format_sources` shape inputs and outputs.
- Return sources: `format_sources` emits metadata-only source objects (no full document text) so the caller can verify grounding.
- Verify quality: Pytest checks validation, prompt variables, retrieval, fallback behavior, source metadata, and route status codes.

## 3. LangChain Component Mapping

Map the manual workflow to LangChain-supported pieces.

- Prompt string maps to: `ChatPromptTemplate` with system + human messages.
- Chroma search logic maps to: `langchain_chroma.Chroma` vector store with `similarity_search_with_score`.
- Direct model call maps to: `ChatOllama` from `langchain_ollama`.
- Function-to-function workflow maps to: A LangChain runnable sequence `prompt | llm | StrOutputParser()`.
- Manual output cleanup maps to: `StrOutputParser` plus a small wrapper that strips whitespace and rejects empty answers.
- Manual testing maps to: Pytest tests that inject `FakeVectorStore` and `FakeChain` to exercise the service deterministically.

## 4. Response Contract

List the fields a successful response should include.

- `answer`: A short, grounded string the engineer can act on.
- `sources`: A list of source metadata objects (`source_id`, `title`, `category`, `section`, `chunk_id`, `distance`) without full document text.
- `langchain`: Debug metadata (chain expression, component names, retrieved count, retrieved chunk IDs, top_k, context character count, fallback flag, score type).

## 5. Fallback Behavior

Explain what the system should do when no approved context is available.

When retrieval returns no scored documents, or all retrieved documents are blank, the service must skip the model call and return a safe fallback response. The `answer` says it does not have enough approved runbook context to answer reliably, `sources` is an empty list, and `langchain.fallback` is `true`. This protects engineers from acting on invented guidance during incidents.

## 6. Verification Plan

List at least four checks you should run before trusting the refactor.

- Run `pytest` and confirm all validation, formatter, prompt, retrieval, service, and route tests pass.
- Seed Chroma with `python seed_chroma.py` and curl `POST /api/ask` with a known runbook question; verify the answer cites the correct `source_id` and `chunk_id`.
- Send an off-topic question (e.g. "What is the office lunch policy?") and confirm the response is the fallback answer with empty sources and `fallback: true`.
- Send malformed payloads (missing question, blank, too short, too long, non-object) and confirm `HTTP 400` with the right `error` code.
- Simulate a downstream failure (broken vector store / model) and confirm the route returns `HTTP 502` with `error == "langchain_service_error"`.

## 7. Reflection

Explain what LangChain simplified and what may be harder to inspect.

LangChain simplifies wiring: a single `prompt | llm | StrOutputParser()` expression replaces hand-rolled prompt formatting, model invocation, and response parsing. The `ChatPromptTemplate` makes input variables explicit and reusable, and the Chroma + Ollama adapters keep retrieval and embeddings consistent.

What is harder to inspect is the inside of the chain: any intermediate transformation between components is hidden behind operator overloading, so debugging a malformed prompt or unexpected parser output requires either logging at each boundary or running the components manually. That is why we still return `langchain` debug metadata (chain expression, retrieved chunk IDs, context characters, fallback flag) on every response, and why we keep the orchestration responsibilities (validation, retrieval choice, fallback rules, source formatting) explicit in our own code rather than delegating them to a higher-level chain.
