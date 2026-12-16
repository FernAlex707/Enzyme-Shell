# Lets the tests import enzyme_shells.py from the project root.
#
# Importing enzyme_shells runs only its definitions (parameters, the selected shell
# design and the functions); the run_part*() functions are not called.

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
