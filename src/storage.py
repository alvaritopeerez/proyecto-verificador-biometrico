"""Perfiles de usuario en disco.

Por cada usuario se guardan solo los embeddings (128 números por muestra de
cara, 192 por muestra de voz) y unos metadatos. No se guardan fotos ni
grabaciones: con un embedding no se puede reconstruir la cara ni la voz de
forma directa, y si alguien copia la carpeta se lleva mucho menos que con las
imágenes. Borrar un usuario elimina su carpeta entera.
"""
import json
import re
import shutil
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config
from metrics import centroid


@dataclass
class Profile:
    slug: str
    name: str
    face_embeddings: np.ndarray
    voice_embeddings: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def face_model(self):
        return centroid(self.face_embeddings)

    @property
    def voice_model(self):
        return centroid(self.voice_embeddings) if len(self.voice_embeddings) else None

    @property
    def has_voice(self):
        return len(self.voice_embeddings) > 0


def slugify(name):
    text = unicodedata.normalize("NFKD", name.strip().lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:40]


def user_dir(slug, base=None):
    return Path(base or config.USERS_DIR) / slug


def save_profile(name, face_embeddings, voice_embeddings, meta=None, base=None):
    slug = slugify(name)
    if not slug:
        raise ValueError("El nombre no puede quedar vacío")
    folder = user_dir(slug, base)
    folder.mkdir(parents=True, exist_ok=True)
    face = np.asarray(face_embeddings, dtype=np.float32).reshape(len(face_embeddings), -1)
    voice = (np.asarray(voice_embeddings, dtype=np.float32).reshape(len(voice_embeddings), -1)
             if len(voice_embeddings) else np.zeros((0, 192), dtype=np.float32))
    np.savez(folder / "perfil.npz", cara=face, voz=voice)
    info = {"nombre": name.strip(), "creado": time.strftime("%Y-%m-%d %H:%M:%S"),
            "muestras_cara": int(len(face)), "muestras_voz": int(len(voice))}
    info.update(meta or {})
    (folder / "perfil.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return slug


def load_profile(slug, base=None):
    folder = user_dir(slug, base)
    data = np.load(folder / "perfil.npz")
    meta = json.loads((folder / "perfil.json").read_text(encoding="utf-8"))
    return Profile(slug, meta.get("nombre", slug), data["cara"], data["voz"], meta)


def list_profiles(base=None):
    root = Path(base or config.USERS_DIR)
    if not root.exists():
        return []
    out = []
    for folder in sorted(root.iterdir()):
        if (folder / "perfil.npz").exists() and (folder / "perfil.json").exists():
            try:
                meta = json.loads((folder / "perfil.json").read_text(encoding="utf-8"))
                out.append((folder.name, meta.get("nombre", folder.name)))
            except (OSError, json.JSONDecodeError):
                continue
    return out


def exists(name, base=None):
    slug = slugify(name)
    return bool(slug) and (user_dir(slug, base) / "perfil.npz").exists()


def delete_profile(slug, base=None):
    """Borra los archivos del usuario y luego su carpeta.

    En Windows, si el proyecto está en OneDrive, el programa de sincronización a
    veces bloquea un momento la carpeta y no deja quitarla aunque ya esté vacía
    (pasó en las pruebas: WinError 5). Por eso primero se borran los archivos, que
    es lo que importa, y la carpeta se intenta quitar varias veces. Si al final se
    queda vacía, no pasa nada: sin perfil.npz no cuenta como usuario."""
    folder = user_dir(slug, base)
    if not folder.exists():
        return False
    for item in list(folder.iterdir()):
        for attempt in range(5):
            try:
                shutil.rmtree(item) if item.is_dir() else item.unlink()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.3)
    for _ in range(5):
        try:
            folder.rmdir()
            break
        except OSError:
            time.sleep(0.3)
    return True
