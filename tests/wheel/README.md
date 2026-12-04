CI and release run the session walkthrough from a temporary directory against
the published-layout wheel installed with the `proxy` extra. The test uses the
fake upstream and request examples from `docs/investigating-a-session.md`.

Provider compatibility replay remains a coverage gap. The existing provider
payloads and the walkthrough are synthetic. The repository's fixture history
and project issues and pull requests yielded no sanitized provider wire capture
with traceable provenance. [PR #4](https://github.com/miggy-code/Panoptes/pull/4)
describes a real message fingerprint regression and supplies a constructed
request test. A provider replay needs a sanitized fixture tied to its original
compatibility report, with the affected endpoint and expected behavior recorded.
