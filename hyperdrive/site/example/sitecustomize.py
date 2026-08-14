"""Example site hook: runs at interpreter startup on the compute node.

A machine profile can prepend this directory to ``PYTHONPATH``::

    python_init:
      pythonpath_prepend:
        - "hyperdrive/site/example"

Python imports any importable ``sitecustomize`` module automatically at
startup, before user code runs. That makes this the right place for
site-specific workarounds that must take effect before the first ``import
torch`` -- for example disabling a backend whose on-disk cache deadlocks on a
shared network filesystem, or pinning a threading environment variable that a
library reads at import time.

Keep hooks narrow and loud: guard every import so a missing dependency cannot
break the interpreter for unrelated jobs, and print what was changed so it
shows up in the job log rather than silently altering behaviour.
"""

import os


def _apply() -> None:
    # Example: make the hook's effect visible in the job's stdout. Replace the
    # body with whatever your site actually needs.
    if os.environ.get("HYPERDRIVE_SITE_HOOK_QUIET") != "1":
        print("[site hook] hyperdrive/site/example/sitecustomize.py loaded")

    # Example of the guarded pattern for a real workaround:
    #
    # try:
    #     import torch
    # except Exception:
    #     return
    # torch.backends.cudnn.enabled = False
    # print("[site hook] disabled cuDNN (shared-filesystem lockfile workaround)")


_apply()
