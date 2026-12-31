# WorkScope Project Rules

1. **Strict Scope & Isolation:** Never modify `db.py`, `main.py`, `payments/`, `handlers.py`, subscription logic, auto-radar, or menu buttons unless explicitly requested.
2. **Root & `parsers/` Mirror Parity:** Whenever editing `hh_parser.py`, `search_api_parser.py`, `aggregator.py`, or `llm_service.py`, always keep the root file and its copy inside `parsers/` byte-identical.
3. **Zero Secrets in Code or Git:** Never hardcode API keys, bot tokens, payment secrets, or GitHub PAT tokens in source files or `.git/config`. Always read secrets from `os.getenv(...)`.
4. **Serper Free-Tier Query Rule:** Never put parentheses `(...)`, boolean `OR`, double quotes `"..."`, `site:`, or `-inurl:` inside Serper search queries (use clean space-separated keywords only).
5. **Mandatory Verification:** After any code change, always run `py -3 -m py_compile` on all touched files and execute `tests/test_pvz_search.py` to confirm zero regressions.