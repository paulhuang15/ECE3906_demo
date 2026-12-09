"""Extract an official unencrypted TI installer without executing installation.

Uses the MIT-licensed dade CookFS reader in .tools/vendor/dade-master. Writes only
default/programfiles payload members, preserving compiler licenses and manifests.
No installer actions, registry changes, or shortcut creation are executed.
"""
from pathlib import Path
import hashlib
import json
import sys
import typing
import lzma

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if not hasattr(typing, "assert_never"):
    from typing_extensions import assert_never
    typing.assert_never = assert_never
sys.path.insert(0, str(ROOT / ".tools/vendor/dade-master"))
from dade.bitrock import InstallBuilderFile
from dade.bitrock import sansio
original_decompress = sansio.decompress_page
def read_ti_lzma_page(page):
    # TI's unencrypted custom pages contain a standard .lzma-alone stream after
    # the CookFS 255 marker. No passwords, installer code, or actions are used.
    if page[:2] == b"\xff\x5d":
        return lzma.LZMADecompressor(format=lzma.FORMAT_ALONE).decompress(page[1:])
    return original_decompress(page)
sansio.decompress_page = read_ti_lzma_page

source = ROOT / ".tools/downloads/ti_cgt_c2000_25.11.1.LTS_windows-x64_installer.exe"
destination = ROOT / ".tools/ti-cgt-c2000_25.11.1.LTS"
expected = "2e269e4c07cb8b6e122d3d0519efbe673478b953b02b77f0fb7c3c33c68810fa"
digest = hashlib.sha256(source.read_bytes()).hexdigest()
if digest != expected:
    raise ValueError("Official compiler installer SHA-256 does not match the pinned payload")
count = 0
with InstallBuilderFile(source) as archive:
    if archive.is_encrypted:
        raise ValueError("Only unpack unencrypted public installer payloads")
    for name in archive.namelist:
        prefix = "default/programfiles/"
        if not name.startswith(prefix):
            continue
        out = (destination / name[len(prefix):]).resolve()
        out.relative_to(destination.resolve())
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(archive.read(name))
        count += 1
report = {"source_url": "https://www.ti.com/tool/download/C2000-CGT/25.11.1.LTS", "installer_sha256": digest, "method": "Unencrypted CookFS archive extraction; installer never executed", "reader_source": "https://github.com/Tatsh/dade", "files": count, "directory": str(destination)}
(ROOT / "logs/compiler_extraction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
