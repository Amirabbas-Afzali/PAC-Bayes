"""Preference-shaped Gaussian codes for Occam bounds on quantised adapters (the Beyond Simplicity proposal).

Modules:
    coords       the adapter coordinates w, in the order Lamb et al.'s quantiser codes them
    fisher       the reference Fisher F = E_x[p0 (1 - p0) g_x g_x^T] at w = 0 (Definition 1)
    code_length  the Gaussian cell code, its closed-form bound (Lemma 2) and the grid mixture
    occam        the kl-inverse Occam bound (7)
    hypothesis   decoding a LoRA-GT certificate file back to (c, q)
"""
