"""Default-deny gate for historical held-out evaluation scripts.

Importing this module does not read a dataset, list a directory, or load a
checkpoint. Both the explicit argument and the protocol flag must be true.
The protocol flag stays false until a separate final-evaluation protocol is
approved. This file does not approve that protocol.
"""

HELD_OUT_PROTOCOL_APPROVED = False


def require_held_out_authorization(approved=False):
    """Refuse before any held-out dataset access or model evaluation."""
    if HELD_OUT_PROTOCOL_APPROVED is not True or approved is not True:
        raise SystemExit(
            "Held-out evaluation is refused before dataset access. "
            "Default execution is denied. A separate final-evaluation "
            "protocol has not been approved."
        )
