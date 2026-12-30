"""Application configuration."""
import os
import secrets

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _secret_key():
    """Use SECRET_KEY from the environment, otherwise keep one in instance/."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    folder = os.path.join(BASE_DIR, "instance")
    path = os.path.join(folder, "secret.key")
    os.makedirs(folder, exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(secrets.token_hex(32))
    with open(path, encoding="utf-8") as fh:
        return fh.read().strip()


class Config:
    APP_NAME = "RetainEdu"
    INSTITUTION = "RetainEdu College of Engineering and Science"
    SECRET_KEY = _secret_key()
    DATABASE = os.environ.get("RETAINEDU_DB", os.path.join(BASE_DIR, "retainedu.db"))
    DATASET_DIR = os.path.join(BASE_DIR, "datasets")
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    REPORT_DIR = os.path.join(BASE_DIR, "reports")
    MAX_CONTENT_LENGTH = 20 * 1024 * 1024
    ALLOWED_DATA_EXT = {".csv", ".xlsx"}
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 8
