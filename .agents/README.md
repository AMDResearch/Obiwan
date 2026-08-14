# Agent skills

Task-specific guidance for AI coding agents, in a tool-neutral layout. Each
skill is plain markdown with optional templates and scripts alongside it, so any
agent can read it directly.

```
.agents/
└── skills/
    └── <skill-name>/
        ├── SKILL.md      # the skill itself
        ├── templates/    # copyable starting points (optional)
        └── scripts/      # helper scripts (optional)
```

`AGENTS.md` at the repository root is the entry point and points here. Files
under `.cursor/` are thin shims that reference these canonical documents, so
there is exactly one copy of every skill to keep current.

## Available skills

| Skill | Read it when |
|---|---|
| [diffusion-forcing-architecture](skills/diffusion-forcing-architecture/) | You need the mental model and the math before touching any diffusion-forcing code. Read this before the other three. |
| [diffusion-forcing-inference](skills/diffusion-forcing-inference/) | You are building or refactoring a diffusion-forcing inference pipeline. Covers the unified denoise loop, the adapter contract, and the failure modes that are easy to reintroduce. |
| [diffusion-forcing-training](skills/diffusion-forcing-training/) | You are fine-tuning a backbone so that diffusion-forcing inference produces good output, including the LoRA strategy and history-guidance-aware augmentation. |
| [diffusion-forcing-validation](skills/diffusion-forcing-validation/) | You are validating a pipeline or debugging collapsed output. Maps observed symptoms to specific causes. |
| [run-regression-gate](skills/run-regression-gate/) | You are submitting a regression gate to a cluster and interpreting the result. |
| [experiment-report](skills/experiment-report/) | You are writing up a completed run with figures and metrics. |

## Adding a skill

Create `skills/<name>/SKILL.md` with a short front-matter description of when
the skill applies, then the guidance itself. Write for an agent that has the
repository open but no prior context: state the contract, the failure modes,
and how to verify the work. Link to real files rather than restating them, so
the skill does not drift as the code changes.

Add a row to the table above, and if you use Cursor, add a shim under
`.cursor/` that points at the canonical file rather than duplicating it.
