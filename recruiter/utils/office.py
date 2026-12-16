import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def _find_libreoffice() -> str:
    executable = shutil.which("soffice") or shutil.which("libreoffice")
    if executable:
        return executable

    if os.name == "nt":
        for path in (
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ):
            if os.path.isfile(path):
                return path

    raise RuntimeError(
        "Legacy .doc files require LibreOffice to be installed on the server."
    )


def convert_office_document(file_path: str, output_dir: str, target_format: str) -> str:
    executable = _find_libreoffice()
    os.makedirs(output_dir, exist_ok=True)
    output_extension = target_format.split(":", 1)[0]
    output_path = os.path.join(
        output_dir, f"{Path(file_path).stem}.{output_extension}"
    )

    with tempfile.TemporaryDirectory(prefix="libreoffice-profile-") as profile_dir:
        command = [
            executable,
            "--headless",
            "--nologo",
            "--nodefault",
            f"-env:UserInstallation={Path(profile_dir).resolve().as_uri()}",
            "--convert-to",
            target_format,
            "--outdir",
            output_dir,
            file_path,
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    if result.returncode != 0 or not os.path.isfile(output_path):
        details = (result.stderr or result.stdout).strip()
        message = f"LibreOffice could not convert {Path(file_path).suffix} to {output_extension}."
        if details:
            message = f"{message} {details}"
        raise RuntimeError(message)

    return output_path
