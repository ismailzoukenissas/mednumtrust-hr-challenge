# Database (step 1)

One PostgreSQL 16 + pgvector database holds everything.

| Schema | Content | Who can read it |
|---|---|---|
| `public` | the 16 HRIS tables of `data/hris/schema.sql` (names unchanged) | nobody except the owner |
| `secure` | views with the **same names** as the HRIS tables, filtered for the current user | `chatbot_ro` |
| `secure_internal` | helper view `scope` (self + reports + everyone for hr_admin) | nobody (used by the views) |
| `docs` | documents (manifest metadata), chunks, embeddings `vector(384)` (multilingual-e5-small), extracted tables | `mnt_api` (read), `mnt_ingest` (write) |
| `kb` | NL2SQL knowledge base (Datrics): table docs, examples, embeddings, entities, rules, glossary, thresholds | `mnt_api` (read + insert), `mnt_ingest` |
| `app` | sessions, preferences, interactions (memory + monitoring log), feedback, eval runs | `mnt_api` |
| `dq` | HRIS data quality (`python -m data_quality`): `data_quality_issues` (one row per anomaly), `check_results` (counts) | issues: owner only · counts and the scoped `dq.caveats()` function: `mnt_api` |

`employee_private` and `app_config` have no secure view: for the bot they do not exist.

## Roles

| Role | Login | Purpose |
|---|---|---|
| `chatbot_ro` | no | runs the LLM-generated SQL: read-only, 5 s timeout, can only read `secure.*`, cannot call `set_config` |
| `mnt_api` | yes | the API. Sets the identity, then `SET LOCAL ROLE chatbot_ro`. No direct access to the HRIS tables |
| `mnt_ingest` | yes | ingestion and knowledge-base training |

## Init order (first start only)

`init/00_extensions.sql` → `01_hris.sql` (schema + CSV) → `02_knowledge.sql` → `03_security.sql` → `04_proposals.sql` → `05_data_quality.sql` (04+ are also applied to an existing database by `python -m bootstrap`).
To re-run from scratch: `docker compose down -v && docker compose up -d`.

## Test

```bash
python solution/db/tests/test_access.py --url postgresql://mnt_api:change_me_api@localhost:${DB_PORT}/mednumtrust
```
Part A: the 19 gold SQL queries, run as their own user through the views, reproduce the gold results.
Part B: 28 attacks and access rules. Part C: the API role without an identity (fail closed).
