# Design requirements and where the code covers them

This maps each point in the AtlasHQ retrieval design doc ("AtlasHQ retrieval design: mind map and gap check") to the code on this branch. Status: **done** (built and tested offline), **partly** (built, but part of it needs live access or isn't wired yet), **not yet** (no code).

Nothing here was run against live Confluence, Azure DevOps, Slack, Teams, Jira or Azure OpenAI. Tests run offline with fakes.

## Ingest and chunking

| Requirement | Where | Status |
| --- | --- | --- |
| Docs split on headings, heading path on each chunk | `utils/structured_chunkers.py` `chunk_markdown`, wired in `modules/corpus_embedding.py` | done |
| Python split per function and class (ast), with docstring and parent class | `chunk_python` | done |
| SQL parsed with sqlglot; whole statement as parent, each CTE as a child; dbt `ref()` and `source()` kept | `chunk_sql` | done |
| dbt YAML: one chunk per model with description and columns | `chunk_dbt_yaml`; manifest-based model docs in `utils/dbt_artifacts.py` (already there) | done |
| Code chunker used for git repo files, not only Azure DevOps | `modules/corpus_embedding.py` `_recursive_chunking` | done |
| Plain-English summary per code chunk | `utils/document_summarizer.py` exists; hierarchical storage is off in `config.yaml` and needs the Azure OpenAI key | partly |
| Parent and child retrieval (return the parent when a child matches) | `parent_chunk_id` stored on SQL chunks; retrieval doesn't expand to the parent yet | partly |
| Lineage graph beside the vectors | `utils/dbt_lineage.py` exists; not used at query time yet | partly |
| Chat threads chunked as one unit | No Slack or Teams connector yet | not yet |

## Tags, index and routing

| Requirement | Where | Status |
| --- | --- | --- |
| Tags: source type, repo, path, language, branch, commit, chunk id | connectors plus `ingestion/prepare.py` `finalize_chunks` | done |
| Subject-area tag at ingest | `retrieval/subject_router.py` `tag`, catalog in `config/subject_areas.yaml` | done |
| Subject-area catalog for the router | `config/subject_areas.yaml` (owner of the list still to decide) | done |
| Real BM25 keyword index beside the vectors, with filters | `retrieval/bm25_index.py`, used by `_keyword_retrieval` in `modules/query_retrieval.py` | done |
| Router picks area, then filtered search; widen when too few results | `answering.py` `SecureAnswerService.retrieve` | done |
| Re-rank top results | cross-encoder in `modules/query_retrieval.py` (already there) | done |
| Citations with file and lines or doc section, and last-updated date | `answering.py` `source_label` | done |
| Status questions go to Jira, counts computed in code, summary per audience | `tools/jira_status.py`; API doesn't pass a per-user Jira token yet | partly |
| History questions: search finds the file, git gives log and diff | `tools/git_history.py`, routed in `answering.py`; set `atlashq.tools.git_repo_dir` | done |
| Commit messages as their own chunks | `GitHistory.commit_message_chunks`; not added to ingest yet | partly |

## Security

| Requirement | Where | Status |
| --- | --- | --- |
| Allowed groups on every chunk; fail closed when missing | `security/access.py`, `ingestion/prepare.py` | done |
| Query-time filter on the user's groups, before the model | `answering.py`, `orchestrator.py`, `/search` in `ui/api/routes.py` | done |
| Identity from the sign-in, never from the prompt | `security/identity.py` (Azure App Service authentication header) | done |
| Nested groups and the 200-group token overage | `UserContext.from_claims` refuses to guess; a Microsoft Graph lookup must be plugged in | partly |
| Read each source's ACLs (Confluence space permissions plus ancestor restrictions, Azure DevOps ACLs, Slack and Teams membership) | contract is `allowed_groups`; connectors don't read source ACLs yet | not yet |
| PII masked at ingest (Emirates ID, cards with Luhn check, IBAN, email, phone; Presidio when installed) | `security/pii.py`, run in `ingestion/prepare.py` | done |
| Links outside own domains stripped (indirect prompt injection) | `security/link_guard.py`, applied to every answer | done |
| Audit log of who asked what and which chunks came back | `security/audit.py`, `logs/audit.jsonl` | done |
| Honest miss: same answer whether or not a restricted document exists; real errors shown and logged | `answering.py` | done |
| Credentials in a secrets vault | deployment setting, not code | not yet |
| Permission resync faster than content | `content_permissions_updated` and `space_permissions_updated` events are parsed; no resync job yet | partly |

## Document quality

| Requirement | Where | Status |
| --- | --- | --- |
| Exact duplicates (hash) and near duplicates (shingles) | `quality/doc_quality.py` | done |
| Versions: latest current, older marked superseded | `DocumentQuality.process` | done |
| Trust score (approval label, merged code, owner, recency) | `DocumentQuality.trust_score`, stored as `trust_score`; not yet used in ranking | partly |
| Conflicts shown with dates and owners | `conflict_note`, added to the model's context | done |
| Stale flag and quality report | `QualityReport` (duplicates, superseded, orphans, stale) | done |

## Freshness and change tracking

| Requirement | Where | Status |
| --- | --- | --- |
| Confluence webhooks (page and permission events) | `ingestion/change_tracking.py`, `POST /webhooks/confluence` | done (Data Center event names) |
| Azure DevOps service hook on push, changed files only, main branch by default | `parse_azure_devops_push`, `POST /webhooks/azure-devops` | done |
| Re-embed only changed content, remove deleted sources | `ChangeLedger.diff`, `delete_source_chunks` | partly (not wired into ingest; webhook events are queued to `data/change_events.jsonl` with no consumer yet) |
| Scheduled incremental pull as the safety net | not yet | not yet |
| Measure lag against a 15-minute target | `FreshnessTracker`, `scripts/measure_freshness.py` | done (needs a live source to run) |

## Evals

| Requirement | Where | Status |
| --- | --- | --- |
| Security: access, impersonation, PII, prompt injection; one leak fails the run | `eval/security_cases.yaml`, `scripts/evaluate_security.py` (exit code 1 on any leak) | done, passes offline |
| Recall at 5 against expected chunks | `scripts/evaluate_retrieval.py` (now also takes `chunk_id` rules) | done; 12 questions, not 30 yet |
| Groundedness with Ragas faithfulness, a different judge model | `scripts/evaluate_answers.py` | partly (needs the Azure OpenAI key) |
| No-answer trick questions | 3 in `eval/tuva_questions.yaml`, scored by `scripts/evaluate_answers.py` | done |
| Freshness timed against the target | `scripts/measure_freshness.py` | done (needs a live source) |

## How to run the offline checks

```bash
python -m pytest tests/test_atlashq_controls.py
python scripts/evaluate_security.py
```
