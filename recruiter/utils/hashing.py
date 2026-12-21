import hashlib
import re
from typing import Optional


def normalize_phone_number(phone: Optional[str]) -> Optional[str]:
    """Return digits-only phone identity when it has enough digits to be useful."""
    digits = re.sub(r"\D", "", str(phone or ""))
    return digits if len(digits) >= 6 else None


def phone_number_match_pattern(phone: Optional[str]) -> Optional[str]:
    """Build a regex matching a phone number despite spaces or punctuation."""
    digits = normalize_phone_number(phone)
    if not digits:
        return None
    return r"^\D*" + r"\D*".join(digits) + r"\D*$"

def generate_identity_hash(name: str, email: str) -> str:
    """
    Generates an ultra-strict deterministic hash only for valid resume identity data.
    Prevents invalid resumes from creating hashes like Unknown|None.
    """

    invalid_values = ["unknown", "none", "null", "n/a", "na", ""]

    name_value = str(name).strip().lower() if name else ""
    email_value = str(email).strip().lower() if email else ""

    # Safety guard
    if name_value in invalid_values or email_value in invalid_values:
        raise ValueError("Cannot generate identity hash for invalid resume data")

    # 1. Clean Name: Only alphanumeric characters
    name_clean = re.sub(r'[^a-zA-Z0-9]', '', name_value)

    # 2. Clean Email
    email_clean = email_value

    # 3. Combine with a strict separator
    combined = f"{name_clean}|{email_clean}"

    return hashlib.sha256(combined.encode()).hexdigest()