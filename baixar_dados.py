"""Baixa só as fotos das folhas e os rótulos do repositório de Esgario et al. para dataset/."""
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/esgario/lara2018"
ORIGEM = "classification/dataset"
DESTINO = Path(__file__).parent / "dataset"


def git(*args):
    subprocess.run(["git", *args], check=True)


if __name__ == "__main__":
    if (DESTINO / "leaf").exists():
        raise SystemExit("dataset/leaf já existe. Apague a pasta se quiser baixar de novo.")

    # Pasta temporária: caminho curto (limite de 260 caracteres do Windows) e limpeza automática.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        clone = Path(tmp) / "lara"
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(clone))
        git("-C", str(clone), "sparse-checkout", "set", "--no-cone", f"/{ORIGEM}/leaf/", f"/{ORIGEM}/dataset.csv")
        git("-C", str(clone), "checkout")

        DESTINO.mkdir(exist_ok=True)
        shutil.copy(clone / ORIGEM / "dataset.csv", DESTINO / "dataset.csv")
        shutil.copytree(clone / ORIGEM / "leaf", DESTINO / "leaf")

    print(f"Pronto: {len(list((DESTINO / 'leaf').glob('*.jpg')))} fotos em {DESTINO / 'leaf'}")
