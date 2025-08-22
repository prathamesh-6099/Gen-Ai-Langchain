## Flask app

Run the Flask version of the app:

```bash
uv pip install -r pyproject.toml
uv run -m flask --app chatapp.app run
```

Or with Python directly:

```bash
uv run python -m chatapp.app
```

Environment variables required:

- `GROQ_API_KEY`
- `LANGCHAIN_API_KEY`


