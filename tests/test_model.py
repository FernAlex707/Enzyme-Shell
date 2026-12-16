# The model's verification tests.
#
# The test functions are written in enzyme_shells.py itself (the "test_" functions
# just before the Run section), so that `python enzyme_shells.py --test` works without
# pytest. This file hands every one of them to pytest, so a test added to the script
# is picked up here automatically.

import enzyme_shells

for _name in dir(enzyme_shells):
    if _name.startswith("test_") and callable(getattr(enzyme_shells, _name)):
        globals()[_name] = getattr(enzyme_shells, _name)

del _name
