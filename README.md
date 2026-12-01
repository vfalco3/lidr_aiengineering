# lidr_aiengineering

#session 2  (arrancar fastapi)
uv run uvicorn app.main:app --reload


##session3 (arrancar chat)
uv run streamlit run app

##test
uv run pytest app/tests/prompts tests -v

uv venv --python 3.13 --force


uv python pin 3.13

uv lock
uv sync
uv run pytest tests/test_embedding_schemas.py tests/test_embedding_chunker.py tests/test_embedding_embedder.py tests/test_embedding_router.py tests/test_compare.py -v