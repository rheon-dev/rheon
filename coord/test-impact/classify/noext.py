"""pytest plugin: the compiled extension cannot be imported."""
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name == "rheon._rheon":
            raise ImportError("blocked: static-check classification")
        return None
sys.meta_path.insert(0, _Block())
