"""Create a throwaway C2PA signing chain and print the `modal secret create` command.

    python scripts/make_c2pa_certs.py            # writes secrets/c2pa_chain.pem + secrets/c2pa_key.pem (git-ignored)
"""
import shlex, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cageshift.provenance import make_dev_certs

chain, key = make_dev_certs(Path("secrets"))
print(f"wrote {chain} and {key} (never commit these)\n\nCreate the Modal secret:\n")
print("modal secret create cageshift-c2pa "
      f"C2PA_CERT_CHAIN_PEM={shlex.quote(chain.read_text())} C2PA_PRIVATE_KEY_PEM={shlex.quote(key.read_text())}")
print("\nColab: add both PEM texts as Colab secrets with the same names.")
