# EXP-011 F10 membership freeze

**Frozen at.** 2026-11-27T20:26:22.838088+00:00  
**Status.** Membership **frozen**. Training **not authorized**. Held-out 600 **closed**.

This is an immutable F10 freeze of the verified 16,538-image training list. It is not a training grant.

## Protocol decision

- **Current state.** Live hashes of the 16,538 CSV and EXP-008 parent matched the approved evidence immediately before freeze. `MANIFEST_FROZEN = True`. `EXECUTION_AUTHORIZED = False`. `HELD_OUT_600_AUTHORIZED = False`.
- **Relevant requirements.** Protocol freeze-before-train; F10 authorization 27 November 2026; preserve 492-val, material mapping, 40 exclusions, official 005/007/008 records, contaminated evidence, qualified 600 close-out.
- **Risk assessment.** Setting `EXECUTION_AUTHORIZED` here would start training without a separate grant. It was left False. `train.run()` must still abort.
- **Evidence.** `frozen_summary.json` SHA-256 `c4de7a4c10dfe3d115c942e917075576d57ee10c8ad9a6ccd8bf8d56637bb314`. Machine record `freeze.json`.
- **Decision.** F10 freeze **GO**. Training authorization **NO-GO**. 600 scoring **NO-GO**.
- **Next action.** Stop. Await a separate EXP-011 training grant.
- **Retraining impact.** None from this freeze. A clean EXP-011 run is still required after training authorization.

## Frozen hashes

| Artifact | SHA-256 |
|---|---|
| Training manifest 16,538 | `bfad441b4f74bb7d75984b3697035dfb5e9fd830645a01f4baa5ff0db1622437` |
| EXP-008 parent | `93d3317978b5732cedf4757125fd092fcc89182c99b5a682155299ac23127ae4` |
| Frozen summary | `c4de7a4c10dfe3d115c942e917075576d57ee10c8ad9a6ccd8bf8d56637bb314` |
| Class weights JSON | `49e8c3922afd7beebc92074aec6c93341edef6d58c72ceecf8e23ff3ae0485e8` |
| Validation 492 | `4b82f0a68cbe0e30b67c8316fd8230e340e5cdf956f7d8a387a47c258ac111cc` |
| TrashNet train 2,016 | `bc768a67584e2be3b758a3390de3d90ffb3c4bb90b27e158e422dcf1d468e549` |
| 40 exclusions CSV | `c83da23998a5af32f1d5d53b70aa6d80f8fe45fa73ebedbd86d742ddee214513` |
| Unfrozen summary snapshot | `5eb9851e6075052e3da3ac905f2bb3384ad338b306a0f9e4c0dbe802c0764720` |
| Contaminated 16,578 CSV (preserved invalid) | `d855879f97a82181fb9dda00390884345bc045fbf05d0fa9a534b27740b900ce` |

Membership files in `results/retraining_2026/manifests/exp011_proposed_16538_2026_11_27/` are mode 444.

## Membership

Training 16,538 = TrashNet 2,016 + TACO 3,652 + Household 5,657 + Garbage v2 5,213.  
Classes: cardboard 2,061; glass 2,615; metal 2,219; paper 2,416; plastic 6,189; trash 1,038.  
Weights `N/(6 n_c)`: cardboard 1.3373766779880316; glass 1.0540471637985978; metal 1.242151119122728; paper 1.1408664459161149; plastic 0.4453600473959175; trash 2.655427103403982.

Mapping `comment10_category_policy_2026_11_26`. Seed 42. Adam 1e-5. Batch 32. Steps 517. Max 15. Patience 5. Selection: first maximum `val_accuracy`.

F9 preflight.json was not overwritten.
