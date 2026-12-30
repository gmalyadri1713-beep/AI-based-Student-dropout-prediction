# RetainEdu

AI-Based Student Dropout Prediction and Early Intervention System Using Machine Learning and Deep Learning.
Python 3.11, Flask, SQLite, scikit-learn, XGBoost, PyTorch, SHAP, Bootstrap 5 and Chart.js.

## Start on Windows

1. Install Python 3.11 (64-bit) and select "Add python.exe to PATH".
2. Double-click `setup.bat` once.
3. Double-click `run.bat` and open http://127.0.0.1:5000

| Role | Username | Password |
|---|---|---|
| Admin | `admin` | `Admin@123` |
| Teacher | `teacher1` to `teacher8` | `Teacher@123` |
| Student | `24ECE004` or any student ID | `Student@123` |

## Commands

```
python app.py                         start the application
python train_models.py                train all nine models again
python database.py --reset            restore the sample database
python datasets/download_uci.py       download the UCI dataset
python train_models.py --data datasets/uci_student_dropout.csv
python -m pytest                      run the tests (pip install pytest)
```

## Datasets

- `datasets/institutional_students.csv`: 4,000 records made by `datasets/generate_dataset.py`.
- UCI "Predict Students' Dropout and Academic Success" (id 697, CC BY 4.0): use **Model training > Download dataset**.
  Enrolled students are left out by default because their final outcome is unknown. The rule can be changed before training.

## Documents

`docs/Project_Report.docx`, `docs/Testing_Documentation.docx`, `docs/Installation_Guide.docx` and `docs/diagrams/`
(architecture, DFD level 0 and 1, use case, ER).
