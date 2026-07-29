#!/usr/bin/env python3
"""Baixa embeddings word2vec PT-BR pré-treinados do repositório NILC/USP
(http://www.nilc.icmc.usp.br/nilc/index.php/repositorio-de-word-embeddings-do-nilc)
e extrai para models/nilc/. Arquivo grande (algumas centenas de MB) — rodar
uma vez, manualmente, quando quiser usar o backend NILC em vez do word2vec
treinado no corpus próprio.

O host oficial da NILC (143.107.183.175) está historicamente instável e no
momento não serve mais os arquivos pelo endpoint antigo — quando o download
direto falha, este script cai automaticamente para o espelho mantido em
https://huggingface.co/nilc-nlp, que publica os mesmos vetores em formato
safetensors, e converte para o texto word2vec que o resto do projeto espera.

Uso:
    python scripts/download_nilc_embeddings.py --variant skip_s100
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file
from tqdm import tqdm

from nlp_representation_from_scratch.representations.static_embedding import DEFAULT_NILC_PATH

# Variantes CBOW/skip-gram do repositório oficial NILC, menores dimensões
# primeiro (download mais rápido). Todas em formato word2vec texto dentro do zip.
_NILC_BASE_URL = "http://143.107.183.175:22980/download.php?file=embeddings/word2vec"
VARIANT_URLS = {
    "cbow_s50": f"{_NILC_BASE_URL}/cbow_s50.zip",
    "cbow_s100": f"{_NILC_BASE_URL}/cbow_s100.zip",
    "cbow_s300": f"{_NILC_BASE_URL}/cbow_s300.zip",
    "skip_s50": f"{_NILC_BASE_URL}/skip_s50.zip",
    "skip_s100": f"{_NILC_BASE_URL}/skip_s100.zip",
    "skip_s300": f"{_NILC_BASE_URL}/skip_s300.zip",
}

# Mesmas 6 variantes, espelhadas por nilc-nlp em https://huggingface.co/nilc-nlp
# como (embeddings.safetensors, vocab.txt) — usado quando o host oficial cai.
_HF_VARIANT_REPOS = {
    "cbow_s50": "nilc-nlp/word2vec-cbow-50d",
    "cbow_s100": "nilc-nlp/word2vec-cbow-100d",
    "cbow_s300": "nilc-nlp/word2vec-cbow-300d",
    "skip_s50": "nilc-nlp/word2vec-skip-gram-50d",
    "skip_s100": "nilc-nlp/word2vec-skip-gram-100d",
    "skip_s300": "nilc-nlp/word2vec-skip-gram-300d",
}


def _download(url: str, dest: Path) -> None:
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            bar.update(len(chunk))


def _download_from_nilc(variant: str, out: Path) -> None:
    url = VARIANT_URLS[variant]
    zip_path = out.parent / f"{variant}.zip"
    print(f"Baixando {variant} de {url} ...")
    _download(url, zip_path)

    print("Extraindo...")
    with zipfile.ZipFile(zip_path) as zf:
        txt_names = [n for n in zf.namelist() if n.endswith(".txt")]
        if not txt_names:
            raise RuntimeError(f"Nenhum .txt encontrado dentro de {zip_path}")
        with zf.open(txt_names[0]) as src, open(out, "wb") as dst:
            shutil.copyfileobj(src, dst)
    zip_path.unlink()


def _download_from_hf_mirror(variant: str, out: Path) -> None:
    """Fallback quando o host oficial da NILC está fora do ar: baixa o mesmo
    conjunto de vetores do espelho nilc-nlp no Hugging Face (formato
    safetensors + vocab.txt) e escreve no formato texto word2vec
    (`<vocab_size> <dim>` seguido de `<palavra> v1 v2 ... vn` por linha) que
    `KeyedVectors.load_word2vec_format` espera."""
    repo_id = _HF_VARIANT_REPOS[variant]
    print(f"Host oficial da NILC indisponível — baixando espelho de https://huggingface.co/{repo_id} ...")

    vectors_path = hf_hub_download(repo_id=repo_id, filename="embeddings.safetensors")
    vocab_path = hf_hub_download(repo_id=repo_id, filename="vocab.txt")

    vectors = load_file(vectors_path)["embeddings"]
    with open(vocab_path, encoding="utf-8") as f:
        vocab = [line.rstrip("\n") for line in f]
    if len(vocab) != vectors.shape[0]:
        raise RuntimeError(
            f"vocab.txt tem {len(vocab)} palavras mas embeddings.safetensors tem {vectors.shape[0]} vetores"
        )

    print("Convertendo para o formato texto word2vec...")
    vocab_size, dim = vectors.shape
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"{vocab_size} {dim}\n")
        for word, vec in zip(vocab, vectors.astype(np.float32)):
            f.write(word + " " + " ".join(f"{x:.6f}" for x in vec) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANT_URLS), default="skip_s100")
    parser.add_argument("--out", type=Path, default=DEFAULT_NILC_PATH)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    try:
        _download_from_nilc(args.variant, args.out)
    except requests.exceptions.RequestException as exc:
        print(f"Falha ao baixar do host oficial da NILC ({exc}).")
        _download_from_hf_mirror(args.variant, args.out)

    print(f"Embeddings NILC ({args.variant}) prontos em {args.out}")


if __name__ == "__main__":
    main()
