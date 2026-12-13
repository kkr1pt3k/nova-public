"""Owner-only vault: an encrypted JSON file only the owner's PIN can open.

The PIN is never stored. It is stretched with scrypt into a Fernet key; a PIN is correct
only if that key decrypts the vault. Failed attempts are counted per server process (not
per browser tab), so opening new tabs doesn't reset the lockout.
"""
import base64
import hashlib
import json
import os
import threading
import time

from cryptography.fernet import Fernet, InvalidToken

import config

VAULT_FILE = config.OWNER_DIR / "vault.json"
MIN_PIN_LENGTH = 6


class WrongPin(Exception):
    pass


class LockedOut(Exception):
    def __init__(self, seconds: int) -> None:
        super().__init__(f"Too many attempts. Try again in {seconds // 60 + 1} min.")
        self.seconds = seconds


_lock = threading.Lock()
_failures = 0
_locked_until = 0.0


def _derive_key(pin: str, salt: bytes) -> bytes:
    raw = hashlib.scrypt(pin.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024 * 1024, dklen=32)
    return base64.urlsafe_b64encode(raw)


def vault_exists() -> bool:
    return VAULT_FILE.exists()


def _write(key: bytes, salt: bytes, data: dict) -> None:
    VAULT_FILE.parent.mkdir(parents=True, exist_ok=True)
    token = Fernet(key).encrypt(json.dumps(data).encode())
    tmp = VAULT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"v": 1, "salt": base64.b64encode(salt).decode(), "token": token.decode()}))
    os.replace(tmp, VAULT_FILE)  # atomic: a crash mid-save can't corrupt the vault


def create_vault(pin: str, data: dict) -> None:
    if len(pin) < MIN_PIN_LENGTH:
        raise ValueError(f"PIN must be at least {MIN_PIN_LENGTH} characters.")
    salt = os.urandom(16)
    _write(_derive_key(pin, salt), salt, data)


def _open(pin: str) -> tuple[bytes, bytes, dict]:
    stored = json.loads(VAULT_FILE.read_text())
    salt = base64.b64decode(stored["salt"])
    key = _derive_key(pin, salt)
    try:
        data = json.loads(Fernet(key).decrypt(stored["token"].encode()))
    except InvalidToken:
        raise WrongPin() from None
    return key, salt, data


def unlock(pin: str) -> tuple[bytes, bytes, dict]:
    """Return (key, salt, data) for the right PIN. Raises WrongPin or LockedOut."""
    global _failures, _locked_until
    with _lock:
        now = time.time()
        if now < _locked_until:
            raise LockedOut(int(_locked_until - now))
        try:
            result = _open(pin)
        except WrongPin:
            _failures += 1
            if _failures >= config.OWNER_MAX_TRIES:
                _failures, _locked_until = 0, now + config.OWNER_LOCKOUT_MIN * 60
            raise
        _failures = 0
        return result


def save(key: bytes, salt: bytes, data: dict) -> None:
    _write(key, salt, data)


def change_pin(old_pin: str, new_pin: str) -> None:
    if len(new_pin) < MIN_PIN_LENGTH:
        raise ValueError(f"PIN must be at least {MIN_PIN_LENGTH} characters.")
    _, _, data = _open(old_pin)
    create_vault(new_pin, data)
