"""Tiny helpers shared by run.py / view.py / compare.py: terminal menu, scene file listing and loading."""
import glob, importlib.util, os

ROOT = os.path.dirname(os.path.abspath(__file__))


def choose(title, items, default=None):
    """items: list of (value, label). Returns the chosen value (Enter = default)."""
    print(f"\n{title}")
    for i, (_, label) in enumerate(items, 1):
        mark = "  (default)" if default is not None and items[i - 1][0] == default else ""
        print(f"  {i}) {label}{mark}")
    while True:
        s = input("> ").strip()
        if not s and default is not None:
            return default
        if s.isdigit() and 1 <= int(s) <= len(items):
            return items[int(s) - 1][0]
        print(f"  enter a number 1-{len(items)}")


def scene_files():
    """(path, 'name - first docstring line') for every scene file."""
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "scenes", "*.py"))):
        name = os.path.splitext(os.path.basename(p))[0]
        doc = ""
        with open(p) as fp:
            src = fp.read()
        if src.startswith('"""'):
            doc = src[3:].split("\n", 1)[0].strip().rstrip("\"").strip()
        out.append((p, f"{name:22s} {doc}"))
    return out


def load_module(path):
    """Import a scene file (scenes/*.py) as a module."""
    spec = importlib.util.spec_from_file_location("scene", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
