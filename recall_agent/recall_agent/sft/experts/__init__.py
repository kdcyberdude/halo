"""One module per site (two for the larger ones); importing it registers its experts (core.EXPERTS). A module that
does not import (someone is editing it) is skipped with its traceback, so the other sites' experts still run."""
import importlib
import traceback

for _name in ("cross", "cross2", "forge", "forge2", "forum", "forum2", "mail", "network", "network2", "shop", "shop2"):
    try:
        importlib.import_module(f"{__name__}.{_name}")
    except Exception:
        print(f"experts.{_name} failed to import:")
        traceback.print_exc()
