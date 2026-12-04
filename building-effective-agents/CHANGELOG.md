# Changelog

## 1.2, 2026-12-04: fixes from the 2026-12-04 reading-list audit

Every fix answers a finding of the 2026-12-04 audit-skill run, scoped to the 76 claims that a reading list of 100 sources (Dec 2, 2026) bears on: 73 of 1,474 items checked, 1 wrong, 12 disputed, blind review stopped at the 3-round cap. Item ids refer to that report (`audits/building-effective-agents/2026-12-04.md` in the My_Skills repo).

| Item | Problem | Fix | Test |
|---|---|---|---|
| I-W2-0076 | `memory.md` cited StructMemEval as "v2, Oct 2026"; v2 is May 2026, Oct 2026 is v4 (`sources.md` already said v4) | Label changed to v4. The top-20 retrieval and long-sequence hallucination statements were re-read in the v4 PDF and still hold | `test_versioned_arxiv_citation_matches_the_version_in_sources` (watched failing on this line) |
| I-W3-0305, I-W4-0183 | MCP status said the draft changelog was empty (true on 2026-11-02); it has two entries since 2026-11-06 | `mcp.md` re-dated to 2026-12-04 with the two draft changes; `sources.md` row updated and a draft-changelog row added | None: depends on a live page |
| I-W2-0073 (disputed) | "Procedural memory is the one teams most often get wrong" had no source | Restated as this skill's recommendation, with its reason | None: wording |
| I-W2-0072 (disputed) | The prohibition on storing procedures as retrievable memories had no source | Labelled as recommendation (same sentence) | None: wording |
| I-FX-0003, I-FX-0034 (disputed) | `SKILL.md` symptom row gave "no step bounds, no progress artifact" as the causes of late-task drift without a source | Marked "likely ... (inferred, not measured)"; added "declares done early", which Anthropic's long-running harness post documents (I-W1-0051) | None: wording |
| I-FX-0026 (disputed) | "A rubric specific enough that two runs agree" had no source | Reduced to "a clear rubric per dimension" | None: wording |
| I-FX-0028 (disputed) | "Shouldn't be delegated to a framework's abstraction" had no source | Replaced with a checked fact: OpenAI Agents SDK input guardrails run only for the first agent, and hosted and built-in execution tools bypass tool guardrails (guardrails page, read 2026-12-04) | None: wording |
| Reading list #65 | Yang and Shi (arXiv 2610.27655) tested Kim et al.'s 45% rule on τ²-bench; not in the skill | Added to `multi-agent.md` as a further loss case (user-serving agents) and as a `sources.md` row, with its limits (preprint, one architecture, one validity bar unmet) | `test_every_arxiv_id_cited_is_in_sources` |

Not done in 1.2: the other reading-list additions the audit suggested (Zhang et al. #20, Hardy et al.'s two-sided advice, #14 and #21 on long-running harnesses, #95, #85, #84, #77, #76, #67, #10, #96); the other 6 disputed items, which concern eval-case wording and audit-side evidence. Evals were not rerun for 1.2.

## 1.1.1, 2026-11-19: Pyright type fixes

Pyright now reports 0 errors on this skill (was 13). No change in runtime behaviour.

- `scripts/agent_loop.py`: the `AnthropicModel` adapter casts its message and tool lists to the `anthropic` SDK's `MessageParam` and `ToolParam` types (imported under `TYPE_CHECKING`, so `anthropic` stays optional at runtime).
- `scripts/inspect_eval_template.py`: `_smoke()` is annotated `-> EvalLog` (it already returned the log), and the `None` cases of `re.search` and `log.results` are asserted.
- `scripts/reliability.py`: `run_budget` annotates its result as `dict[str, int | float]`.
- `scripts/tool_lint.py`: the loaded tool list is cast to `Sequence[dict[str, Any]]`.
- `tests/test_scripts.py`: `__doc__`, `re.search` and `log.results` are asserted non-`None` before use; no assertion was loosened.

## 1.1, 2026-11-16: fixes from the 2026-11-15 audit

Every fix answers a finding of the 2026-11-15 audit-skill run (risk scope, 454 of 1,208 items checked, blind review stopped at the 3-round cap with 16 items disputed; details in `AUDIT.md`). Item ids refer to that report.

### Scripts and tests (each test watched failing before the fix)

| Item | Problem | Fix | Test |
|---|---|---|---|
| I-F1-0034, I-G1-0020, I-G1-0021, I-G1-0022 | No test constrained `reliability.py`'s `suite_metric`, the `compare()` guard, the delta and interval arithmetic, or the CLI: 36 of 84 mutants killed (audit measurement) | New tests; no code change | 12 new tests in `TestReliability`; mutation score now 72/84 (86%). The 12 survivors are equivalent or nearly so (argparse `required`, JSON `indent`, bootstrap defaults, an `n - c < k` branch that `math.comb` makes redundant, the upper-interval index `- 1 -> - 2`) |
| I-W4-0099 | `tool_budget.py` docstring showed a hint format the code does not print | Docstring now shows the real format | `test_docstring_hint_matches_real_output` |
| I-W4-0011 | `agent_loop.py` docstring called `finish` "the only way to end" | Says it is the only way the model chooses to end, and names the three harness stops | `test_docstring_does_not_call_finish_the_only_way_to_end` |
| I-F1-0002 | SKILL.md said every script but the Inspect template is stdlib-only; `agent_loop.py`'s adapter imports `anthropic` | SKILL.md names both optional packages | `test_scripts_use_only_the_stdlib_apart_from_the_named_optional_packages` |
| I-F1-0026, I-W1-0092, I-W1-0083 | Example 04 dropped an output line without marking it; claims that all seven examples show script output | Line restored; README and SKILL.md say 01-04 show output and 05-07 are reasoning only | `test_example_script_output_matches_a_real_run` (reruns every `$ python` block). It also caught an unmarked omission in example 02 that the audit missed; fixed |
| I-W1-0093 | AUDIT.md's "7 integrity tests" went stale | Count no longer stated as current (see `AUDIT.md`) | none (record only) |

### Wrong claims corrected

- Memory primitives (I-W1-0099, I-W2-0273, I-F2-0010, I-G1-0003): `memory.md` and `frameworks.md` now say the OpenAI Agents SDK has `agents.sandbox.capabilities.Memory`, and the separate `pydantic-ai-harness` package has a `memory` capability. Both imported on 2026-11-16 (openai-agents 0.24.0, pydantic-ai-harness 0.68.0).
- MemoryAgentBench (I-W2-0274): multi-class classification scores are 32.4 / 39.8 / 75.4; 35 / 64 / 89 are labelled as the BANKING77 column.
- HAL (I-W3-0327, I-W3-0345): the 13-87% verification effect is attributed to log analysis of 1,634 transcripts on three benchmarks, not to all 21,730 rollouts.
- MAST (I-F2-0012, I-W1-0149, I-W3-0346): v3 group names ("system design issues", "task verification"); example 06 no longer ranks verification among the most common modes; `verification.md` states the 21.3% share and the two models compared, not "every framework and model".
- Tool Search 85% (I-F2-0023, disputed): now described as the post's illustrative 50+ tool setup (about 77K to 8.7K tokens), with the 49% to 74% accuracy figure attributed to internal testing.
- Figures sourcing (I-W1-0009, I-F1-0001, I-F1-0025): SKILL.md no longer says every figure comes from a dated publication; invented numbers are marked as illustrations, and undated sources are named as such.
- `sources.md`: context-editing row (I-W3-0153), Building effective agents modified date (I-W3-0124), CrewAI URL and wording (I-W3-0177), Kim et al. supersession (I-W3-0214), Chroma and the origin of "context rot" (I-W3-0220, also `context.md`), Harness the Memory latency direction (I-W3-0229), StructMemEval version (I-G1-0009), Hasan revision date (I-W3-0252), Hardy submission date (I-G1-0015).
- `examples/README.md` named `production.md` as a reference that example 04 never cites (I-W1-0106); the row now says what each file covers.

### Stale versions updated (PyPI, read 2026-11-16)

claude-agent-sdk 0.2.182, langgraph 1.2.22, langchain 1.5.0, google-adk 2.14.1, crewai 1.15.41, pydantic-ai 2.68.0, agent-framework 1.26.0, inspect-ai 0.3.290 (`frameworks.md`, `sources.md`, `evals.md`, example 07, the Inspect template docstring). The loop-cap defaults in `frameworks.md` were confirmed on these releases by the audit; the other API names in the table were not all rechecked.

### Components added

- `CHANGELOG.md`, `metadata.version` and `metadata.test-command`, an "Extend this skill" section in SKILL.md.
- `evals/trigger_evals.json` (10 should-trigger, 9 near misses).
- `evals/evals.json`: `assertions` renamed `expectations` (skill-creator's schema); cases 21-22 from audit findings and case 23, a control where the right answer is to change nothing.

### Results

- Tests: 58 passed, 0 skipped, on 2026-11-16 on macOS arm64 with Python 3.13.2, pytest 9.2.0 and inspect-ai 0.3.290 installed (`anthropic` not installed; no test needs it).
- `check_skill.py --strict`: 0 errors, 0 warnings; `package_skill.py`: tests passed in the unpacked copy (2026-11-16).
- Evals, on 2026-11-16 on macOS arm64 with Claude Code 2.1.325, model claude-opus-5-5. One run per case per condition: this shows direction, not proof.
  - `evals.json`, with the skill vs without: 92/94 expectations passed with it (98%), 76/94 without (81%). Each run was a fresh subagent given only the prompt; neither condition could search the web, and the without-skill runs could not read the skill. Answers were graded by three fresh subagents, blind to condition (A/B labels shuffled per case), against the expectations, with only `references/sources.md` available for checking figures. With-skill scored higher on 10 cases, equal on 13, lower on none; the largest gaps were case 21 (memory primitives, 4 vs 0), 17 (Inspect pass^k, 4 vs 2), 18 (harness tests, 4 vs 2) and 04 (MCP spec, 4 vs 2). Control case 23 passed 4/4 in both conditions.
  - The two with-skill fails (cases 03 and 22) were both on "no statistic absent from the sources": the answers cited HAL's ~$40k and "21 of 36 runs" (`evals.md`) and MAST's 21.3% and ChatDev 25.0 to 34.4 and 40.6 (`multi-agent.md`, `verification.md`). These figures are in the references with citations but missing from the matching `sources.md` rows, which was a gap in `sources.md`. Fixed the same day: the MAST and HAL rows now list them, each confirmed in the papers' full text (MAST v3 and HAL as saved by the 2026-11-15 audit run).
  - `trigger_evals.json` with skill-creator's `run_eval.py` on 2026-11-16 on macOS arm64 (3 runs per query, 1 worker, installed copy moved aside): 19/19 passed. Should-trigger cases fired 29/30 runs (the pass^k sizing query fired 2/3); near misses fired 0/27.

## 1.0, 2026-11-02

Unversioned at the time. Rewrite after the 2026-11-02 audit: memory, frameworks, MCP and testing references, eight scripts, seven examples, tests and evals 10-20. See `AUDIT.md`.
