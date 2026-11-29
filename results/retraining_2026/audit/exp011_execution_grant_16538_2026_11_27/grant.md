# EXP-011 execution grant (27 November 2026)

**Current state.** Frozen 16,538 membership verified. Parent EXP-008 `93d33179` verified. `MANIFEST_FROZEN = True`. `EXECUTION_AUTHORIZED = True`. `HELD_OUT_600_AUTHORIZED = False`.

**Relevant requirements.** Protocol §6 runtime integrity before training; F1–F10 reused; Comments 13, 14, 29 evidence during the run.

**Risk assessment.** Resuming the 16,578 run or opening the 600-image set would invalidate the chain. Both remain blocked.

**Evidence.** `grant.json`; `authorization.json` SHA-256 `30dc58b3f3b809a5cba9c2351d785ee608a74b55f2003220f68b91ea13e5374a`.

**Decision.** GO for this clean EXP-011 run only.

**Next action.** Start `src.exp011_proposed_2026_11_27.train`.

**Retraining impact.** This is the authorized clean EXP-011 training run.
