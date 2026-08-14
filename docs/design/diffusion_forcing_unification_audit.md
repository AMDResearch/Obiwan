# Auditing a Pipeline Rewrite Before Writing It

## Summary

This document describes how a second video-generation pipeline was migrated onto the shared
diffusion-forcing primitives described in
[Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md), and what the
validation gates found.

The migration was preceded by a read-only audit — a **simulate before you cut** pass — that produced
a file-by-file simulated diff, a disruption budget for the pipeline that was *not* being changed, a
risk register, and a set of acceptance gates, all before a line of code moved. That pass cost a
fraction of the implementation effort and paid for itself three times over: it found a latent
correctness bug that changed the parity expectations for the whole rewrite, it established that the
already-migrated pipeline could be left completely untouched, and it separated a code-location
decision that was generating disagreement from a code-behaviour change that was not.

The audit answered four questions:

1. What changes structurally in the pipeline being rewritten?
2. How is the already-unified pipeline disrupted, given a hard constraint of "ideally, not at all"?
3. Where do the shared primitives belong long-term?
4. What can break, and what new tests and gates are needed?

The sections below follow that order, then report what the gates actually measured after the
rewrite landed — including one finding that contradicted the audit's own prediction.

---

## 1. Why audit a rewrite before writing it

A pipeline rewrite has an unusual risk profile. The change is large (roughly 600 lines in one file,
plus configuration, driver, and test migration), almost entirely mechanical, and validated by
end-to-end jobs that take hours and cost real GPU time. That combination punishes the normal
write-then-review loop: by the time a gate fails, the diff is too large to bisect cheaply, and each
retry is a multi-hour cycle.

The audit inverts the loop. Reading the source pipeline, the target pipeline, the shared primitives,
and every consumer of the API being removed is comparatively cheap, and produces a plan concrete
enough to be reviewed as if it were a diff. Disagreements about approach surface while they still
cost nothing to resolve.

The name is the important part: **simulate the diff, do not sketch the design**. A design sketch
says "rewrite the denoise loop to use the shared primitives". A simulated diff says "here is the
signature change on `generate()`, here are the five helpers that get deleted, here is the one import
line in the training module that turns out to be orphaned, and here are the two educational scripts
that will break". The second one is falsifiable by `grep`, and every claim in it was checked that
way.

---

## 2. The method

The audit read, without editing:

- Both pipelines — the one to be rewritten and the one serving as the reference.
- The legacy guidance module slated for deletion.
- The three shared primitives and the vectorized solver.
- Both diffusion-forcing adapters and the backbone subclass.
- The training module, the driver script, and every inference configuration file.
- Every test touching the API being removed.

From that it produced five artifacts, in this order:

1. **A structural comparison** of the two pipelines, split into what already matched, what
   diverged and had to change, and what diverged and should be left alone.
2. **A simulated diff**, file by file, in dependency order, with explicit delete/keep/migrate
   decisions.
3. **A disruption budget** enumerating every place the change could touch the pipeline that was not
   being modified, each checked individually.
4. **A risk register** with likelihood, severity, and a concrete mitigation per row.
5. **Acceptance gates** defined before implementation, so success criteria could not drift to match
   whatever the code happened to do.

The ordering matters. The structural comparison is what makes the simulated diff short: once you
know the two pipelines already share a skeleton, the rewrite is "adopt the reference layout", not
"invent a layout".

---

## 3. Finding: the two pipelines already shared a skeleton

Comparing the pipelines concern by concern showed that the reference was essentially the legacy
pipeline plus the three primitives plus one extracted helper.

Already aligned: class entry points with both single-window and streaming methods, text encoding
through a shared encoder, the shape contract at the transformer call, and offload choreography. The
reference had additionally factored out a window-latent helper and a decode helper; the legacy
pipeline had those inline.

The genuine divergences were exactly the four described in the design document, plus one bug:

| Concern | Legacy pipeline | Unified target |
|---|---|---|
| Schedule | Mode string selecting one of two matrix builders | One builder parameterized by `stagger` |
| Guidance | Guidance-object hierarchy with batch expansion and a joint composition | Additive composition with 1–3 sequential passes |
| Renoising | Performed inside the guidance object's prepare step | Explicit primitive, invoked only when the history weight is non-zero |
| Integrator | Two paths: per-frame Euler, or scalar multistep | One path: the vectorized multistep solver |
| Solver selection | A predicate silently chose Euler or multistep from the mode and mask | Single path; the scalar fallback raises above `stagger = 0` |
| Model timestep | Shifted on one path, raw integer levels on the other | Always the solver's warped per-frame timestep |

A third category was equally valuable: divergences that should **not** be unified. The two adapters
differ because the two transformers differ — one modulates per token natively, the other needs a
backbone subclass to accept a per-frame timestep — and unifying the pipelines does not unify the
backbones. Conditioning inputs differ because one model is text-only and supports zero context
frames while the other always has at least one. Writing these down as deliberate keepers prevented
scope creep during implementation and gave the reviewer a reason for each remaining asymmetry.

---

## 4. Finding: a silently ignored guidance scale

The audit found that the legacy pipeline accepted a text guidance scale that its sampling function
never read. The effective guidance was whatever the history-guidance scale happened to be.

This is the kind of bug that survives for a long time, because nothing crashes and the output looks
plausible. Its consequences reached well beyond one wrong number:

- Every previous run of that pipeline was using a different guidance strength than its configuration
  claimed, which had already caused confusion when comparing output against the reference
  implementation.
- **Bit-exact parity with historical output was therefore impossible after the fix**, by
  construction. The rewrite could only target *semantic* parity at matched settings. Establishing
  that before implementation mattered a great deal: without it, the first gate run would have shown
  a large difference against historical output and looked like a regression in the new code.
- The configuration migration became genuinely ambiguous. A file specifying a history-guidance scale
  of 2.0 was, in effect, running text guidance at 2.0. Migrating it literally preserves the numbers;
  migrating it to the reference default of 5.0 preserves the intent. The audit's recommendation was
  to migrate literally, keep the numerical behaviour stable, and document the change loudly — the
  general principle being that a rewrite should change one thing at a time, and it was already
  changing the guidance semantics.

Finding this by reading is the audit's single highest-value outcome. Found later, mid-gate, it would
have been indistinguishable from a rewrite bug.

---

## 5. Finding: the simulated diff

The simulated diff enumerated every file, with a decision per item. Condensed:

| Target | Decision |
|---|---|
| Per-frame Euler step helper | Delete |
| Solver-selection predicate | Delete |
| Both sampling functions (Euler and scalar multistep) | Delete; replaced by one unified loop |
| Guidance-object factory method | Delete; the composition and renoiser primitives replace it |
| Legacy guidance module (~400 lines) | Delete, no replacement file |
| Streaming method | Keep; rewrite its inner call, rename for parity with the reference |
| Text encoding helper | Keep; drop the pad-to-maximum-length step |
| Offload helper, loading helpers | Keep unchanged |

The public signature change was written out as a literal diff, replacing a guidance scale, a
scheduling-mode string, a history-guidance selector, and a history-guidance scale with the four
orthogonal knobs, and renaming the sampler and shift arguments to match the reference pipeline.

The audit also predicted the three places the new loop would differ from the reference version:
passing the per-frame timestep tensor straight to an adapter whose backbone does its own expansion;
supporting zero context frames, in which case the renoiser is a no-op and the composition collapses
to text CFG; and skipping the per-token padding step the other model requires. All three held.

Two supporting findings came from `grep` rather than reading:

- The training module imported a guidance class it never used. Removing the import was a no-op —
  confirmed by searching the module for any use of the name.
- Two educational scripts referenced the guidance API. Because they are reference text rather than
  a validated code path, the recommendation was a header pointing at the new API rather than a
  compatibility shim, on the grounds that a shim kept alive only for non-validated scripts is a
  maintenance liability with no test coverage.

---

## 6. Finding: the disruption budget

The hard constraint on the work was that the already-unified pipeline should ideally not be affected
at all. Rather than asserting this, the audit enumerated every surface through which the change could
reach it and checked each one:

| Surface | Edited? | Assessment |
|---|---|---|
| Reference pipeline module | No | Zero |
| Reference adapter and training module | No | Zero |
| Reference configuration and experiment files | No | Zero |
| Reference driver and parity scripts | No | Zero |
| The three shared primitives | No | Zero |
| The vectorized solver | No | Zero |
| Package public namespace | Yes — five deprecated symbols dropped | Negligible; no reference code path imports them |
| Training module for the rewritten pipeline | Yes — one orphaned import removed | Zero; not in the other import graph |

The conclusion was that runtime impact was zero, and the only theoretical regression vector was an
external caller of the five removed symbols — of which there were none, verified by search.

This table is more useful than it looks. It converts "should be fine" into a checklist a reviewer can
verify independently, and it made the case that the reference pipeline's regression gates did not
need to be re-run as part of the change.

---

## 7. Where do the shared primitives belong

The most contentious question was pure code location, with no behavioural component. Three options
were written up with honest trade-offs.

### Option H: promote to the shared library

Lift the three primitives into a new `holocron.diffusion_forcing` subpackage, alongside the
vectorized solver already living in `holocron/solvers/`, leaving thin re-export shims in the
application package for one release cycle.

*For:* symmetric with the solver, which is already there; genuinely reusable by any future model
family or non-model-specific pipeline; consistent with the library's stated role as pure,
reusable code with no application logic.

*Against:* widens the library's contract from "neural network building blocks" to also include "an
inference paradigm", which is a debatable line; adds a test surface at the library level; requires a
two-step migration.

### Option Y: cluster inside the application package

Keep the primitives in the application package but gather them under a dedicated subpackage.

*For:* lowest disruption — both pipelines and all tests already import from the current locations, so
the move is a handful of import lines; does not widen the library's contract; keeps the primitives
next to the forward-diffusion helpers they are conceptually related to.

*Against:* does not deliver a shared-library story if reuse outside the application ever matters.

### Option F: leave them flat

Change nothing.

*For:* zero churn; the migration becomes purely a pipeline rewrite plus configuration and test
changes.

*Against:* the primitives remain unannotated as shared. A future reader, seeing that they arrived
with one model's pipeline, would reasonably assume they are specific to it — which is exactly the
misreading that created the two-path problem originally.

### The decision, and how it resolved

The audit recommended **deferring the choice entirely**: do the pipeline rewrite first, as a
self-contained change, and treat the location decision as a separate follow-up gated on whether a
third consumer appeared. The reasoning was about failure modes rather than aesthetics — bundling a
library API change with a pipeline rewrite makes a gate failure much harder to bisect, because the
failure could be in either. Splitting them keeps each change independently revertible.

The audit's tentative preference at the time was Option Y, on the grounds that both consumers lived
in the application package, so promotion was not yet motivated.

**The eventual outcome was Option H**, and the reason it changed is instructive. The deferral was
correct as process — the two changes did land separately — but the "wait for a third consumer"
criterion turned out to be the wrong test. What settled it was a simpler observation: once *two*
independent pipelines consumed the primitives unchanged, the primitives had already demonstrated
they were model-agnostic. Every one of the four modules is arithmetic over tensors and callables:

- The scheduling matrix takes integers and produces integers or sigmas.
- The guidance composition takes an opaque callable and returns a weighted sum of its outputs.
- The renoiser takes a caller-supplied forward-diffusion function.
- The solver is a flow-matching integrator whose siblings were already in the library.

None of them can name a model even in principle. The concern that promotion would widen the
library's contract was answered by observing that the contract in question — "pure, reusable, no
application logic" — is a statement about coupling, not about subject matter, and these modules had
zero coupling to either pipeline.

The migration was executed exactly as the option described: primitives moved, re-exports left in
`yoda/models/__init__.py` so existing imports keep working, canonical import path becomes
`holocron.diffusion_forcing`. Runtime behaviour is unchanged, which is what made it safe to do as a
separate step.

The transferable lesson is about sequencing rather than the outcome. Separating "where should this
code live" from "what should this code do" let the behavioural change land on its own schedule and
be validated on its own merits, and let the location question be settled later with better evidence
than was available at the time.

---

## 8. Risk register

Each risk was recorded with a likelihood, a severity, and a mitigation concrete enough to
implement. The rows that earned their place:

**Untested combination: per-frame timesteps into the backbone subclass.** *(Medium likelihood, high
severity.)* The reference pipeline had validated warped per-frame timesteps flowing into a backbone
that performs its own token expansion. The other backbone subclass expected per-frame values but had
only ever been exercised with *integer* schedule levels from the legacy Euler path, never with
warped floats. A sinusoidal time embedding does not care in principle whether its argument is an
integer or a float in the same range, but "in principle" is not evidence. Mitigation: a small CPU
smoke test at tiny shapes asserting finite output, plus the latent-parity gate as a hard blocker.

This risk was correctly identified and turned out to be real — see section 10.

**Configuration migration ambiguity.** *(High likelihood, medium severity.)* Discussed in section 4;
mitigated by migrating literally and documenting.

**Multi-frame streaming context.** *(Medium, medium.)* The unified streaming path supported more than
one context frame in code, but neither pipeline had exercised it — the reference streaming gate used
a single context frame. Mitigation: make the streaming gate use multiple context frames, check the
boundary between windows, and add a unit test asserting the context slots stay clamped every step.

**Removing the Euler path is API-breaking.** *(Low, low.)* No configuration in this repository
selected it, but the change is technically breaking. Mitigation: document it as such.

**Documentation drift.** *(Medium, low.)* An entire concept FAQ and a multi-stage learning path
described the removed API. The concepts remained correct; only names changed. Mitigation: a callout
at the top of each affected document in the same change, with a full rewrite deferred to a
documentation-only follow-up. Rewriting them inline would have doubled the change size for no
behavioural benefit.

The register's value is not the individual rows but the discipline: for each risk, the question
"what would make this safe to ship?" was answered concretely before the risk could become an
argument in review.

---

## 9. Acceptance gates

Gates were specified before implementation, in two tiers.

### Tier 1: CPU unit tests

Fast, hardware-independent, run on every change. The plan added a loop-level integration file
mirroring the reference pipeline's, covering:

- Forward-pass count as a function of the two guidance weights (the 1/2/2/3 table).
- Context-slot preservation across every step when context frames are present.
- Per-frame schedule divergence at `stagger = 1` versus column-uniformity at `stagger = 0`.
- Finite output at intermediate stagger.
- Agreement with the legacy multistep path at column-uniform settings on small CPU shapes.

The primitive-level tests were retained unchanged, which is itself a signal: if a pipeline rewrite
requires editing the primitives' tests, the primitives were not actually reusable.

### Tier 2: end-to-end gates

Four staged gates, each of which first exercises a code path its predecessor did not. This staging
is the core of the methodology — a failure at stage `n` implicates the specific capability stage `n`
adds, rather than the whole system.

| Gate | What it exercises | Pass criterion |
|---|---|---|
| **G0** latent parity | Column-uniform settings against the corresponding non-diffusion-forcing reference pipeline, both driven from one configuration; short and deterministic (10 steps, 17–21 frames, low resolution) | Job exits 0; a latent comparison artifact reports agreement within the configured tolerance |
| **G0-visual** | The same column-uniform path at production settings (50 steps, 81 or 121 frames, full resolution) | Job exits 0; video written; visually meaningful |
| **G1** single-window pyramid | `stagger = 1.0` — the vectorized solver's per-frame warmup and inactive-frame masking, exercised for the first time | Job exits 0; video written |
| **G2** multi-window streaming | Sliding-window generation past the native window length, with multiple context frames | Job exits 0; video written; boundary check artifact present; no discontinuity at window seams |

Three properties make this set work:

**G0 compares latents, not video.** Comparing decoded video folds the decoder's nonlinearity into
the measurement and makes a numeric threshold meaningless. Comparing pre-decode latents gives a
number that means something.

**G0 drives both pipelines from one configuration.** Sampling steps, frame count, seed, guidance
scale, solver, flow shift, and text-encoder device placement are locked in a single file consumed by
both. Encoder placement in particular matters: if one pipeline runs its text encoder in a different
precision than the other, the latents diverge for reasons unrelated to what is being tested. So does
the autocast dtype of the denoise loop — comparing a full-precision run against a reduced-precision
one measures quantization, not correctness.

**G2's criterion is not a single number.** A boundary L2 between windows can be near zero on
*collapsed* windows, since two uniform-colour frames match beautifully. The gate therefore requires
the artifact *and* a visual check.

---

## 10. What the gates measured after the rewrite

Three findings emerged from running the gates, one of which contradicted the audit's prediction.

**The audit predicted tighter parity for the rewritten pipeline. It was wrong, and the reason was
informative.** The prediction was that the rewritten pipeline would show tighter latent parity than
the reference pipeline, because it lacks the per-token expansion step that seemed like the largest
drift source. The measurements came out at roughly 2.7 and 4.0 for the two pipelines — the same
order of magnitude, and both far above the 1e-4 that the primitives achieve in isolation. The
expansion step was not the dominant term.

**The dominant term was the schedule's numeric representation.** With an integer schedule, each
level maps to a sigma by division, and the resulting per-step raw sigma differs from the scalar
reference's float linspace by `s / (S * T)` — small in sigma, but several timestep units at the
model input after the flow-shift warp, and the time embedding amplifies it. Adding a continuous-sigma
schedule mode (`float_sigma=True`, described in the design document) removed this drift at the
primitive level, pinned by a test asserting agreement with the scalar solver at `1e-4`.

**A second term was timestep dtype.** The scalar reference solver stores its timesteps as int64,
truncating the warped float. Feeding the model `999.7998` where the reference fed `999.0` moved the
trajectory measurably, traceable to that single element. Matching the truncation on the
text-to-video path removed it.

**The residual is architectural, and is now understood rather than merely tolerated.** After both
fixes, end-to-end latent difference on real weights remains around 2.7 and 4.0 respectively. The
cause is the one the audit flagged as its top risk: the unified pipeline routes through a
diffusion-forcing adapter whose per-frame timestep embedding path is architecturally distinct from
the reference model's scalar path. These are different computations, not a numerical accident, and
closing the gap means reconciling the two embedding paths rather than tightening a tolerance.

The gate tolerances are therefore set with roughly 25–30% headroom over the measured values, and the
gates function as **drift detectors** rather than as proofs of equivalence. This is a defensible
position precisely because the residual has been decomposed: two terms identified and removed, one
term identified and quantified. An unexplained tolerance of 3.5 would be a smell; an explained one is
a measurement.

Two lessons generalize. First, primitive-level parity does not imply end-to-end parity — the
primitives matched the scalar reference at `1e-4` throughout, while the pipeline sat three orders of
magnitude away, and only per-step instrumentation localized the difference. Second, a parity gate is
worth more when it fails informatively than when it passes: each of these findings came from a gate
that did not pass on the first attempt.

---

## 11. Running this audit for your own port

The methodology transfers to any pipeline rewrite or model port. In order:

1. **Read everything first, edit nothing.** Both pipelines, the primitives, the module being deleted,
   every consumer of the API being removed, every configuration file, every affected test.
2. **Write the structural comparison in three buckets** — already aligned, must change, deliberately
   left divergent. The third bucket is the one people skip and the one that prevents scope creep.
3. **Simulate the diff, file by file, in dependency order.** Explicit delete/keep/migrate per item.
   Every claim about a consumer must be verified by search, not assumed. Orphaned imports and
   forgotten scripts show up here and nowhere else.
4. **Enumerate the disruption budget for whatever you promised not to break**, and check each
   surface individually. "It should be fine" is not a budget.
5. **Write the risk register with mitigations, not just risks.** A risk without a concrete
   mitigation is an opinion.
6. **Define the gates before implementing.** Staged, so each gate adds exactly one capability. Latent
   comparison rather than pixel comparison. One configuration driving both sides. Precision and
   device placement pinned identically.
7. **Separate location decisions from behaviour decisions.** They have different risk profiles,
   different reviewers, and different revert stories. Bundling them makes a gate failure ambiguous.
8. **Expect the audit to be wrong somewhere.** Its value is not that every prediction holds; it is
   that the predictions are specific enough for a gate to falsify. The parity prediction in section
   10 was wrong, and finding out precisely *how* it was wrong is what produced the fix.

---

## Related documents

- [Diffusion Forcing: A Unified Denoise Loop](diffusion_forcing_unification.md) — the design: the
  scheduling matrix, additive multi-axis guidance, history renoising, the vectorized solver, the
  unified loop, and the adapter contract.
