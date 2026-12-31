# Changelog

All notable changes to the `pisama` meta-package are documented here. The package follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.11.0] - 2026-12-31

### Added

- `pisama.auto.run("agent name")` records a whole run as one trace: the recorded model
  calls inside the `with` block belong to it, and it says when an exception, a timeout or a
  cancellation ended the run. `run.stopped("step limit reached")` says it for a loop that
  just stops.
- Recorded model calls carry the standard `gen_ai.response.finish_reasons`, next to the
  older names. For the OpenAI Responses API that includes why a reply is incomplete.
- `post_tool_use_hook` can be registered for the Claude Agent SDK's `PostToolUseFailure`.
  The SDK reports a failed tool only there, so until now it was not seen.
- `build_trace_from_langgraph_events()` marks an event with an `error` as failed.

- `Client.wait(result)` asks the server for the detections of a run that was sent before.

### Changed

- `LangGraphTracer` sends a run in the background, so the graph no longer waits for the
  server. Before you read `last_result`, call `flush()`. It waits for 30 seconds at most
  and returns None if the last run could not be sent.
- `pisama.auto.init()` no longer raises when it can't start recording, for example when the
  `auto` extra is not installed. It logs a warning, and the program runs without recording.
- When a program ends, it waits for 3 seconds at most for what is still being sent. With a
  server that did not answer it waited for 30 seconds or more.

### Fixed

- The Claude Agent SDK hooks keep to their limit of 80 ms. They checked tool inputs of any
  size to the end, about 5 seconds for 1 MB, and the program stood still meanwhile. A check
  that takes too long now ends without a finding and the call goes on.
- No failure inside Pisama reaches the program that it records: not at the start, during a
  step, at the end or while sending. Tests make every function that a recorder uses fail
  once, and the server refuse, hang or answer nonsense.
- A program under `pisama watch` no longer waits 5 seconds for each call when the local
  collector does not answer.
- `LangGraphTracer` no longer breaks the graph it records. With current LangChain versions
  every run ended in an `AttributeError`. It now records the graph, its nodes, model calls
  and tools, and sends the run also when it fails, times out or reaches its step limit.
- A streamed reply that times out or is cancelled was recorded as a success.
- A Responses API reply with the status "failed" was recorded as a success.
- `pisama watch` says when the program itself ended with an error or was killed.
  It showed a green result then.
- `OpenHandsEventStreamAdapter` sends the reason with which OpenHands stopped, such as its
  iteration limit. State changes are no longer sent as empty steps.

## [0.10.0] - 2026-12-31

### Added

- With `pisama-detectors` 0.4.0 or later installed, `analyze()`, `pisama check`,
  `pisama watch` and the MCP server use its `injection` and `persona_drift` checks.
  `injection` then finds more attacks and also reads what tools and searches
  returned. That package is source-available (BSL 1.1). `pisama` stays MIT, does not
  require it, and keeps every built-in check.
- `pisama detectors` shows which installed package a check comes from. Without
  the add-on, it and `pisama analyze` in a terminal end with a line on how to
  install it.
- Any package can supply checks through the entry point group `pisama.detectors`.

## [0.9.2] - 2026-12-31

### Changed

- Requires `pisama-core` 1.13.1. The injection check no longer hangs on long texts, and
  waiting for a job that answers "processing" or "step 3 of 9" is no longer a loop.
- The README counts 2,784 more public runs (BFCL multi-turn, 14 models). There the package
  flags 18 of 779 passed runs, 15 of them from one model that repeats lookups, and 102 of
  2,005 failed ones.

## [0.9.1] - 2026-12-31

### Changed

- Requires `pisama-core` 1.13.0, which runs seven detectors by default instead of 22.
- The README lists the seven detectors that run by default and the 25 that are opt-in
  from `pisama-core` 1.13.0. To keep one in your runs, name it: `--detectors loop,cost`.

## [0.9.0] - 2026-12-31

### Added

- `pisama watch` and `pisama.auto` record async clients, OpenAI's Responses API,
  Anthropic's `client.beta.messages`, `.parse()` and `with_raw_response`.
- `pisama watch` records the tools the model asks for in streamed replies.

### Fixed

- A streamed OpenAI or Anthropic call ends its span when the stream ends, with
  the model, the stop reason and the token counts.
- A problem while recording a call no longer reaches the program.

## [0.8.1] - 2026-12-31

### Fixed

- `client.messages.stream()` works after `pisama.auto.init()` and under
  `pisama watch`. The program got the wrong object, so `stream.text_stream`
  raised `AttributeError`.
- The live hooks stop a call in the Claude Agent SDK. They answered `block`,
  which the SDK rejects, so the call ran anyway. They now answer `deny`.
- The model now reads the hooks' reason, warnings and recovery guidance. They
  were in `systemMessage`, which only the user sees.
- The live hooks count a call once. They counted it before and after it ran, so
  the third identical call was reported as the fifth. The fifth is stopped now.
- After stopping a call, the hooks no longer refuse every later call in the
  session. Only the repeated call is refused, and the agent can do something else.
- Subagents have their own history in the live hooks.
- `pisama watch` records the program's calls. It looked for the old `pisama-auto`
  package, and used a startup file that Python ignores for scripts.
- `pisama watch` says so when nothing was recorded or a check failed, instead of
  "No issues detected".
- `create_check_tool()` works with the SDK's `SdkMcpTool`. The documented
  `custom_tools` option does not exist.

### Changed

- Under `pisama watch`, `pisama.auto.init()` does nothing: the calls go to the
  local summary and not to the platform.

## [0.8.0] - 2026-12-30

Far fewer false findings. 0.7.0 reported a finding for each of 40 recorded agent
runs. 0.8.0 reports none. The 40 are not all good runs: one failed to start its model,
and Claude's reading of the other 39 final answers found a mistake in 23. The default
detectors do not look for wrong answers, so they miss those.

### Changed

- Requires `pisama-core` 1.12 or later.
- Ten detectors that flagged healthy runs are off by default:
  `approval_bypass`, `completion`, `context`, `decomposition`, `derailment`,
  `exploration_safety`, `model_selection`, `persona_drift`, `reasoning_consistency`
  and `task_starvation`. Name them with `detectors=[...]` or `--detectors` to run
  them. The live hooks follow the same default, so they no longer warn about a
  risky command that had no approval before it.
- `check --exclude-detectors` starts from the default detectors, so leaving one
  out does not switch on the opt-in ones.
- `pisama detectors` shows opt-in detectors as "opt-in".

## [0.7.0] - 2026-09-10

### Changed

- `check --json` uses schema 3: per-file assessments and
  `assessment_reporting_complete` describe identified detector reports, not
  whole-trace coverage. `trace_coverage` stays unassessed and `files_clean` stays
  zero. Use `files_no_findings` for absence-of-findings counts. `passed` means
  the severity gate passed with no detector errors, not complete task validation.
- Explicit detector errors cause nonzero exits in analyze, check (including
  `--fail-on never`), replay, smoke and watch. Unknown coverage/abstention alone
  does not fail the severity gate. Consumers must update schema-2 parsers.
- `AnalyzeResult.detector_assessments` is additive. Legacy core 1.10.3 outcomes
  without assessment metadata are unknown, never inferred checked passes.
- Replay comparisons retain assessments and no longer infer a fix from a
  disappearing finding without comparable contract/input provenance.
- Terminal summaries distinguish findings from coverage. This release does not
  itself ship the pending core communication correction or establish calibrated
  confidence, representative accuracy, or successful customer outcomes.
- Response-contract accounting, when supplied by core, is validated against
  actual trace size, record counts and detector outcome. Contradictions are
  rejected. Positional checked/unsupported/outside-scope records omit raw IDs
  and arbitrary metadata; they never certify whole-task business semantics.

## [0.6.5] - 2026-09-10

### Fixed

- Reject unsupported OTLP exports, empty traces and ambiguous span objects in
  local analysis instead of reporting a misleading clean result.
- Reject mixed JSONL trace envelopes and additional rows instead of silently
  discarding evidence. Native spans and supported ATIF inputs remain supported.
- This input-validation release does not change detector calibration or resolve
  false positives in the separately versioned `pisama-core` dependency.

## [0.6.4] - 2026-09-08

### Fixed

- Update the pinned PyPI publishing action to support core metadata 2.5 while
  retaining metadata validation, artifact smoke tests and trusted publishing.
- Include the documentation fixes prepared for 0.6.3. That release failed
  publisher validation before upload; its original Git tag is preserved.

## [0.6.3] - 2026-09-08 (not published to PyPI)

### Fixed

- Replace the retired documentation hostname in package metadata with the
  canonical public README.
- Explain hosted invitation onboarding separately from offline SDK usage,
  including token exchange, OTLP ingestion and diagnosis boundaries.
- Keep SDK instrumentation tests compatible with both older Anthropic clients
  and the 1.4 argument shape. Runtime instrumentation behavior is unchanged.

## [0.6.2] - 2026-07-30

### Fixed

- Remove the legacy License classifier now that PEP 639 license_expression is set (setuptools>=78 forbids both together).

## [0.6.0] - 2026-07-29

### Added

- `pisama.auto` -- consolidated in-package original of the standalone
  `pisama-auto` distribution (zero-code auto-instrumentation for the
  Anthropic/OpenAI SDKs, tracing to either the Pisama platform or a
  self-hosted OTLP collector). New `auto` extra:
  `pip install "pisama[auto]"`.
- `pisama.agents` -- consolidated in-package original of the standalone
  `pisama-agent-sdk` distribution (real-time hooks, tools, and a
  `pisama-openhands-monitor` console script for Claude Agent SDK / Harbor
  integrations). New `agents` and `telemetry` extras:
  `pip install "pisama[agents]"`.
- `pisama.agents.__version__`, aliased to `pisama.__version__` since this
  code no longer releases independently.

Both submodules keep publishing as standalone distributions
(`pisama-auto`, `pisama-agent-sdk`) for this release; those packages become
thin shims re-exporting this module in a later release. A bare
`pip install pisama` pulls in no new required dependencies -- `pisama.auto`
and `pisama.agents` stay behind their respective extras.

## [0.5.7] - 2026-07-29

### Changed

- Disclose the precision boundary of the archived TRAIL run beside the F1
  numbers in the README. The archive scored only annotated errors, so no false
  positive was recordable (`fp = 0` in 14 of 14 categories, `prediction_count`
  equals `mapped_annotations` at 813). Precision is 1.000 by construction rather
  than by measurement, F1 reduces to `2R / (1 + R)`, and the informative figure
  is micro-recall 0.5953. The macro-F1 0.7535 and micro-F1 0.7463 values remain
  arithmetically reproducible; they simply carry no precision information. This
  caveat already shipped in the sibling `pisama-detectors` README and in
  `benchmarks/evidence.json`, and is now carried by the package people install.

## [0.5.6] - 2026-07-28

### Fixed

- Pin `mcp>=1.0.0,<2` so `pip install "pisama[mcp]"` stops resolving mcp 2.0.0,
  which removed the 1.x decorator API that `pisama mcp-server` uses.
- Correct the published README: drop four detectors that do not exist
  (`delegation`, `grounding`, `retrieval_quality`, `compaction_quality`), drop a
  false framework-specific-detectors claim, and correct the TRAIL table.

## [0.5.5] - 2026-07-25

### Changed

- Publish releases through an isolated, tag-verified trusted-publishing
  workflow with complete package tests before the PyPI job can start.

## [0.5.4] - 2026-07-23

### Added

- Add CodeQL, dependency review, and a full-package coverage regression gate.
- Raise full-package test coverage from 23.46% to more than 60% with captured
  Omnigent workflow tests covering ATIF loading, local detection, MCP, OTLP
  collection, replay storage, CI checks, and terminal output.

### Changed

- Require `pisama-core` 1.8.2 so installs include the latest security and
  ingestion-contract hardening.
- Update pinned CI and trusted-publishing actions.

### Fixed

- Preserve named OTLP error statuses when collecting Pisama's own exports.
- Preserve native `error_message` fields when replaying JSONL traces.
- Keep an explicitly selected replay directory isolated from unrelated user
  stores and safely sort mixed timezone-aware and legacy naive timestamps.

## [0.5.3] - 2026-07-23

### Changed

- Published the MIT package source in its own public repository.
- Required `pisama-core` 1.8.1, which contains the Omnigent ingestion API and
  parses standard `Z` timestamps consistently across every supported Python
  version.
- Added standalone CI, type checking, clean-wheel verification, and community
  governance files.
- Corrected the archived TRAIL benchmark figure and linked to its public
  evidence.

## [0.5.2] - 2026-07-23

### Fixed

- Restored compatibility with the published `pisama-core` 1.7.3 package. The
  Omnigent command is registered when its core 1.8 ingestion module is
  available, while all other CLI commands and ATIF platform mapping remain
  usable on core 1.7.3.
- Added an installed-wheel CLI smoke test to prevent a package from passing
  source tests while failing immediately for PyPI users.

### Changed

- Declared Python 3.13 support and corrected the package changelog and issue
  tracker links.

## [0.3.0] - 2026-05-04

### Added

- **`pisama check <path>` CLI command.** Walks a directory or single file, runs the public `pisama._analyze.analyze` API on every saved trace it finds, exits non-zero when any finding meets the configured severity threshold. Useful as a CI gate.
  - Options: `--fail-on {info, warning, error, critical, never}` (default `warning`), `--json` for machine-readable output, `--quiet` to suppress per-file output.
  - Auto-skips noisy directories (`.git`, `.venv`, `node_modules`, `__pycache__`, `.next`, `dist`, `build`).
  - Supports OTEL, Langfuse, Phoenix, and raw JSON trace formats via the existing `pisama._analyze` plumbing.

### Notes

- The richer build-time static analysis surface (parsing n8n workflow JSON or LangGraph Python AST directly) lives in the backend repo today and is not exposed via `pip install pisama`. Targeted for a future release once the architectural extraction into `pisama-core` lands.

## [0.2.0] - earlier

- Initial public release: `pisama analyze`, `pisama detectors`, `pisama mcp-server`, `pisama scrub`, `pisama watch`, `pisama replay`, `pisama smoke` CLI commands.
