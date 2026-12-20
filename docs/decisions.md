<!-- DECISIONS START -->
# Engineering decision records

| Context | Decision | Consequence |
|---|---|---|
| Training-serving skew | Use the saved first-step feature transformer and training frequency counts at inference | No request-time refitting; preserve offline/online parity |
| Rare cancellations and asymmetric costs | Keep saved Part B threshold 0.59; use training cost sweep for human escalation bands | More support workload may be acceptable when missed cancellations are costly; no automatic refusal |
| Customer privacy | Do not persist identifiers or raw request bodies in logs | Lower linkage risk; cannot reconstruct a specific customer incident solely from logs |
| Different city workloads | Audit held-out city selection and error rates, not only pooled accuracy | Small positive samples create uncertainty; mitigation needs fresh validation |
| Changing data and unreliable support answers | Monitor PSI and guardrail failures, require human escalation for uncertainty | More maintenance and human review; never silently replace a model |

## Risk register

| Risk | Impact | Mitigation and owner |
|---|---|---|
| Distance/weather drift | Bad estimates and risk flags | ML engineer: monitor PSI; investigate >0.2, validate on newly labelled data before release |
| Unequal city error rates | Uneven support and missed cancellations | Operations/ML: review city counts and error rates; test mitigation on validation |
| Unsupported policy generation | Wrong customer advice | Support lead: review retrieval and groundedness; refuse or escalate uncertain answers |
| Identifier leakage | Privacy harm | Service owner: minimise logs, enforce output masking, retention and access controls |
| Untrusted model artifacts | Code execution or corrupted results | Release engineer: trusted source, hash verification, pinned environment |
| Over-intervention | Customer friction and agent capacity | Operations lead: human override, non-punitive messaging, review costs |
<!-- DECISIONS END -->
