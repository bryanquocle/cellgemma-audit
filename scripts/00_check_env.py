"""Stage 0 precheck: which packages are available."""
import importlib, sys
print("python", sys.version.split()[0], sys.executable)
for m in ["rdkit", "duckdb", "datasets", "pyarrow", "numpy", "pandas", "scipy", "requests", "huggingface_hub"]:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", "?"))
    except Exception as e:
        print("MISS", m, type(e).__name__)
