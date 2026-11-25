"""Download dos CSVs brutos (commit fixado) para dados/raw/."""
from urllib.request import urlretrieve

from src.config import ARQUIVOS, BASE_URL, DADOS_RAW


def baixar_dados(verbose: bool = True):
    for arquivo in ARQUIVOS.values():
        destino = DADOS_RAW / arquivo
        if destino.exists():
            if verbose:
                print(f"em cache -> dados/raw/{arquivo}")
            continue
        urlretrieve(f"{BASE_URL}/{arquivo}", destino)
        if verbose:
            print(f"baixado  -> dados/raw/{arquivo}")
