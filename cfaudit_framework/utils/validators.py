"""Validation helpers."""
def is_valid_dataset(df):
    try:
        return hasattr(df, "shape")
    except Exception:
        return False
