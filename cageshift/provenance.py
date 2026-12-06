"""Provenance for AI-generated images (course Slide 9: content watermarking / C2PA).

Every Stable Diffusion image gets TWO marks:
  1. A plain PNG text chunk (always works, survives nothing, but human-readable).
  2. A signed C2PA manifest declaring digitalSourceType = trainedAlgorithmicMedia
     (works if `c2pa-python` is installed and a signing cert/key is available).

Certificates: for a capstone a self-made CA + leaf cert is acceptable. Validators will
show the signer as "untrusted" (not on the C2PA trust list) but the manifest, the
AI-generated declaration and the hash binding are all verifiable. `make_dev_certs()`
creates them; keep the key OUT of git (see .gitignore) and in a Modal Secret.
"""
from __future__ import annotations
import datetime as dt, json, os
from pathlib import Path
from PIL import Image, PngImagePlugin

GENERATOR = "cageshift SD1.5 img2img augmentation"


def png_text_mark(img: Image.Image, path: Path, meta: dict) -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text("ai_generated", "true")
    info.add_text("digital_source_type", "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia")
    info.add_text("generator", GENERATOR)
    info.add_text("generation_params", json.dumps(meta, default=str))
    img.save(path, pnginfo=info)


def make_dev_certs(out_dir: Path) -> tuple[Path, Path]:
    """Create a throwaway CA + ES256 leaf cert chain for C2PA signing. Returns (chain_pem, key_pem)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID, ExtendedKeyUsageOID

    out_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "cageshift capstone dev CA"),
                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, "cageshift (student project)")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=730))
          .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                                       key_encipherment=False, data_encipherment=False, key_agreement=False,
                                       encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "cageshift SD augmentation signer"),
                                     x509.NameAttribute(NameOID.ORGANIZATION_NAME, "cageshift (student project)")]))
            .issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    chain = out_dir / "c2pa_chain.pem"; kp = out_dir / "c2pa_key.pem"
    chain.write_bytes(leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM))
    kp.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    os.chmod(kp, 0o600)
    return chain, kp


def _load_creds() -> tuple[bytes, bytes] | None:
    """Cert chain + key from env (Modal Secret / Colab userdata) or files named by env vars."""
    chain, key = os.environ.get("C2PA_CERT_CHAIN_PEM"), os.environ.get("C2PA_PRIVATE_KEY_PEM")
    if chain and key:
        return chain.encode(), key.encode()
    cp, kp = os.environ.get("C2PA_CERT_CHAIN_FILE"), os.environ.get("C2PA_PRIVATE_KEY_FILE")
    if cp and kp and Path(cp).exists() and Path(kp).exists():
        return Path(cp).read_bytes(), Path(kp).read_bytes()
    return None


def c2pa_sign(path: Path, meta: dict, ref_path: Path | None = None) -> bool:
    """Embed a signed C2PA manifest into `path` in place. Returns True on success, False if unavailable."""
    creds = _load_creds()
    if creds is None:
        return False
    try:
        import c2pa
    except ImportError:
        return False
    chain, key = creds
    manifest = {
        "claim_generator_info": [{"name": "cageshift", "version": "1.0"}],
        "title": path.name, "format": "image/png",
        "assertions": [
            {"label": "c2pa.actions.v2", "data": {"actions": [{
                "action": "c2pa.created",
                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
                "softwareAgent": {"name": "Stable Diffusion 1.5 img2img (diffusers)"},
                "parameters": {k: str(v) for k, v in meta.items()}}]}},
        ],
    }
    info = c2pa.C2paSignerInfo(alg=c2pa.C2paSigningAlg.ES256, sign_cert=chain, private_key=key, ta_url=None)
    tmp = path.with_suffix(".c2pa.tmp.png")
    try:
        with c2pa.Signer.from_info(info) as signer, c2pa.Builder(manifest) as b:
            b.sign_file(str(path), str(tmp), signer)
        tmp.replace(path)
        return True
    except Exception as e:  # never let provenance failure silently pass as success
        print(f"[provenance] C2PA signing failed for {path.name}: {e}")
        if tmp.exists(): tmp.unlink()
        return False


def read_c2pa(path: Path) -> dict | None:
    try:
        import c2pa
        with c2pa.Reader(str(path)) as r:
            return json.loads(r.json())
    except Exception:
        return None


def mark_generated(img: Image.Image, path: Path, meta: dict) -> dict:
    png_text_mark(img, path, meta)
    signed = c2pa_sign(path, meta)
    return {"png_text": True, "c2pa": signed}
