"""Datasets, model training, model comparison, bulk import and batch scoring."""
import os
import uuid

from flask import Blueprint, Response, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from config import BASE_DIR, Config
from database import get_db
from ml import nlp, predictor
from ml.preprocessing import DatasetError, prepare
from ml.trainer import ALL_KEYS, family_of, label_of, load_registry, set_active
from services import helpers as h
from services import import_service, training_service

bp = Blueprint("training", __name__, url_prefix="/admin")


def _files():
    """Training files the admin can choose: supplied ones and uploaded ones."""
    found = []
    for folder, kind in ((Config.DATASET_DIR, "Supplied"), (Config.UPLOAD_DIR, "Uploaded")):
        for name in sorted(os.listdir(folder)):
            if os.path.splitext(name)[1].lower() in Config.ALLOWED_DATA_EXT and name not in (
                    "counselling_notes.csv", "student_import_template.csv"):
                path = os.path.join(folder, name)
                found.append({"key": f"{kind}/{name}", "path": path, "kind": kind, "size": os.path.getsize(path),
                              "name": name if kind == "Supplied" else name.split("_", 1)[-1]})
    return found


def _save_upload(prefix):
    upload = request.files.get("file")
    if not upload or not upload.filename:
        raise h.FormError("Choose a file first.")
    name = secure_filename(upload.filename)
    if os.path.splitext(name)[1].lower() not in Config.ALLOWED_DATA_EXT:
        raise h.FormError("Only .csv and .xlsx files are accepted.")
    path = os.path.join(Config.UPLOAD_DIR, f"{prefix}{uuid.uuid4().hex[:8]}_{name}")
    upload.save(path)
    return path


@bp.get("/training")
@h.admin_only
def index():
    return render_template("training.html", files=_files(), status=training_service.status(),
                           models=[(k, label_of(k), family_of(k)) for k in ALL_KEYS],
                           registries={s: load_registry(s) for s in ("institutional", "uci")},
                           has_uci=any(f["name"] == "uci_student_dropout.csv" for f in _files()))


@bp.post("/training/upload")
@h.admin_only
def upload():
    path = _save_upload("")
    try:
        data = prepare(path)
    except DatasetError as exc:
        os.remove(path)
        raise h.FormError(str(exc)) from None
    flash(f"Dataset accepted: {data['schema'].upper() if data['schema'] == 'uci' else 'Institutional'} format, "
          f"{data['rows']} usable rows, dropout rate {data['dropout_rate']:.1%}.", "success")
    return redirect(url_for("training.index"))


@bp.post("/training/uci")
@h.admin_only
def download_uci():
    from datasets.download_uci import download
    try:
        flash(f"UCI dataset downloaded: {download()} rows.", "success")
    except Exception as exc:
        flash(f"{str(exc)[:220]} You can also download it in a browser and upload it here.", "danger")
    return redirect(url_for("training.index"))


@bp.post("/training/start")
@h.admin_only
def start():
    chosen = next((f for f in _files() if f["key"] == request.form.get("dataset")), None)
    if chosen is None:
        raise h.FormError("Choose a dataset.")
    keys = [k for k in ALL_KEYS if k in request.form.getlist("models")]
    if not keys:
        raise h.FormError("Choose at least one model.")
    begun = training_service.start(chosen["path"], keys, h.choice("enrolled", "Enrolled rule", ("exclude", "retain")),
                                   h.choice("stage", "Stage", ("full", "first_semester")))
    flash("Training started." if begun else "Another training job is still running.", "info")
    return redirect(url_for("training.index"))


@bp.get("/training/status")
@h.admin_only
def status():
    return training_service.status()


@bp.get("/models")
@h.admin_only
def compare():
    available = {s: load_registry(s) for s in ("institutional", "uci")}
    schema = request.args.get("dataset", "institutional")
    if schema not in available:
        schema = "institutional"
    registry = available[schema]
    if not registry or not registry.get("models"):
        flash("No trained models for that dataset yet.", "info")
        return redirect(url_for("training.index"))
    key = request.args.get("model", registry["active"])
    if key not in registry["models"]:
        key = registry["active"]
    eda = os.path.join(BASE_DIR, "static", "img", "eda", schema)
    return render_template("models.html", registry=registry, schema=schema, key=key, m=registry["models"][key],
                           available=[s for s, r in available.items() if r], nlp=nlp.metrics(),
                           importance=predictor.global_importance(schema, key),
                           eda=[n for n in ("outcome.png", "correlation.png", "distributions.png")
                                if os.path.exists(os.path.join(eda, n))])


@bp.post("/models/activate")
@h.admin_only
def activate():
    schema = h.choice("dataset", "Dataset", ("institutional", "uci"))
    try:
        set_active(schema, request.form.get("model", ""))
    except ValueError as exc:
        raise h.FormError(str(exc)) from None
    flash("Active model changed. Run Assess all students to refresh the results.", "success")
    return redirect(url_for("training.compare", dataset=schema, model=request.form["model"]))


@bp.route("/import", methods=["GET", "POST"])
@h.admin_only
def import_students():
    errors = []
    if request.method == "POST":
        password = h.password()
        path = _save_upload("tmp-")
        try:
            db = get_db()
            added, errors = import_service.import_students(db, path, password)
            db.commit()
            flash(f"{added} students added." + (f" {len(errors)} rows were not added." if errors else ""),
                  "success" if added else "danger")
        except DatasetError as exc:
            raise h.FormError(str(exc)) from None
        finally:
            os.remove(path)
    return render_template("import.html", columns=import_service.IMPORT_COLUMNS, required=import_service.REQUIRED, errors=errors)


@bp.get("/import/template.csv")
@h.admin_only
def import_template():
    with open(os.path.join(Config.DATASET_DIR, "student_import_template.csv"), encoding="utf-8") as fh:
        return _csv(fh.read(), "student_import_template.csv")


@bp.post("/score")
@h.admin_only
def score():
    """Predict every row of an uploaded institutional or UCI file."""
    path = _save_upload("tmp-")
    try:
        frame, schema, _ = import_service.score_file(path)
    except DatasetError as exc:
        raise h.FormError(str(exc)) from None
    finally:
        os.remove(path)
    return _csv(import_service.safe_csv(frame), f"dropout_predictions_{schema}.csv")


def _csv(body, name):
    return Response("\ufeff" + body.lstrip("\ufeff"), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})
