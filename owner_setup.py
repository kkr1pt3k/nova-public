"""Set or change the owner PIN. Run this yourself in a terminal; the PIN is typed hidden.

  python owner_setup.py          set the PIN (first time) or change it

Use at least 6 characters. A longer passphrase protects the encrypted vault better if
someone ever copies the file off this laptop.
"""
from getpass import getpass

import owner


def ask_new_pin() -> str:
    while True:
        pin = getpass("New PIN: ")
        if len(pin) < owner.MIN_PIN_LENGTH:
            print(f"Use at least {owner.MIN_PIN_LENGTH} characters.")
        elif getpass("Repeat new PIN: ") != pin:
            print("They don't match. Try again.")
        else:
            return pin


def main() -> None:
    if owner.vault_exists():
        old = getpass("Current PIN: ")
        try:
            owner.change_pin(old, ask_new_pin())
        except owner.WrongPin:
            raise SystemExit("Wrong PIN. Nothing changed.")
        print("PIN changed. The vault was re-encrypted with the new PIN.")
    else:
        owner.create_vault(ask_new_pin(), {"settings": {}})
        print(f"Owner vault created at {owner.VAULT_FILE}")
    print("Unlock in the app at http://localhost:8501/?owner")


if __name__ == "__main__":
    main()
