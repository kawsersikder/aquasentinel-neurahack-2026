# AquaSentinel change log

## 2026-12-04 · Operator workflow and tournament review

| Rulebook section | Change | Where to inspect it |
|---|---|---|
| §§3–4, 6 · Human ownership | Selecting a DMA clears unrelated case actions. Assign shows the work order, DMA and recipient, and stores the responsible role. Ownership is checked during transitions and verification overrides. The case drawer displays the recorded recipient. | Queue → Case Workflow & Audit → Assign |
| §§3, 8–10 · Uncertainty and freshness | Pressure observation time and last contact are separate. Starter contact times come from supplied events. The prototype marks a monitored pressure sensor stale after six hours without contact. Scenario C supplies explicit statuses and timestamps. Low-confidence decisions require review. | Decision card → Pressure and diagnostic confidence |
| §§7–9 · Rank and explanation | English and Bangla stale alerts report the current rank. After a replay the card also shows the previously displayed rank. The queue distinguishes monitoring, human review and assignment eligibility. Operator actions and next steps precede technical diagnostics. | Queue → decision card → Technical evidence and feed simulation |
| §§8, 11, 15 · Evidence | Citizen evidence opens the stored redacted report with its time, channel, ingest source and, when the active fusion result contains the report, its cluster representative and size. Older records identify an unavailable original source. | Decision card → citizen report ID |
| §§9–10 · Replay and resilience | Browser replays use a separate SQLite database beside the operational database. A reset archives cases and audit entries in the same transaction that clears them. Network failure keeps the last available display read-only and flags an uncertain write for reconciliation. | Demo & Faults → Scenario → Return to operations. Case Workflow & Audit → Export earlier sessions |
| §§4, 8 · Field usability | Narrow screens stack the case panel and retain scrolling within the queue. The acoustic-survey and crew-handoff icons are paired with text. | Field Crew Lead view |
| §§12–14 · Validation evidence | The evaluator counts exact-class and family-aware matches separately. The governance view, benchmark snapshot and model card identify the organizer records as synthetic. The container build includes the reviewed JSON summary. | Governance & Validation; README; model card; demo runbook |

### Verification

- Replayed the organizer scenarios using isolated SQLite data. All 18 automated tests passed, covering B, C, combined B+C, rejection logging, the stale-data dispatch guard, case closure and audit integrity.
- Browser checks exercised selection of a zone without a case, assignment with an owner and recipient, a 390 px layout, isolated Scenario C, loss of connectivity during a write, and opening a newly ingested redacted report with its cluster membership. The field crew view fit a 390 px viewport without horizontal page overflow.
- The CPU validation harness completed. Both scoring methods matched 23 of 24 organizer records. All four role-ablation runs changed the B+C ranking.
- The additional local load check completed 80 reads at concurrency 6 with 139 ms p95 and 24 mixed requests at concurrency 3 with 8.13 s p95. Both phases recorded zero errors. The longer benchmark is in [the load-test report](LOAD_TEST_REPORT.md).
- Local launch and browser checks used FastAPI. The Docker CLI was unavailable for a clean container build.
