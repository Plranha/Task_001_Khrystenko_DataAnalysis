import json
import os
import re
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.datasets import load_iris
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ConfigDict, field_validator

IRIS = load_iris()
FEATURES = tuple(IRIS.feature_names)
SPECIES = tuple(IRIS.target_names.tolist())


def success(data):
    return json.dumps({"status": "success", "data": data}, ensure_ascii=False)


def error(message):
    return json.dumps({"status": "error", "error": str(message)}, ensure_ascii=False)


class DatasetInput(BaseModel):
    dataset: str = Field(description="Назва набору даних, iris")

    @field_validator("dataset")
    @classmethod
    def validate_dataset(cls, value):
        if value.strip().lower() != "iris":
            raise ValueError("Доступний набір iris")
        return "iris"


class StatisticsInput(BaseModel):
    feature: str = Field(description="Ознака: sepal length (cm), sepal width (cm), petal length (cm), petal width (cm)")
    species: str = Field(default="all", description="all, setosa, versicolor або virginica")

    @field_validator("feature")
    @classmethod
    def validate_feature(cls, value):
        value = value.strip().lower()
        if value not in FEATURES:
            raise ValueError("Невідома ознака")
        return value

    @field_validator("species")
    @classmethod
    def validate_species(cls, value):
        value = value.strip().lower()
        if value not in (*SPECIES, "all"):
            raise ValueError("Невідомий вид")
        return value


class ReportInput(BaseModel):
    report_id: str = Field(description="Ідентифікатор локального звіту: літери, цифри, дефіс, підкреслення, до 40 символів")

    @field_validator("report_id")
    @classmethod
    def validate_id(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", value):
            raise ValueError("Некоректний ідентифікатор звіту")
        return value


class SaveReportInput(StatisticsInput, ReportInput):
    pass


def actual_statistics(feature, species="all"):
    idx = FEATURES.index(feature)
    groups = SPECIES if species == "all" else [species]
    out = {}
    for name in groups:
        values = IRIS.data[IRIS.target == SPECIES.index(name), idx]
        out[name] = {"count": int(len(values)), "mean": round(float(np.mean(values)), 4),
                     "std_population": round(float(np.std(values)), 4),
                     "min": float(np.min(values)), "max": float(np.max(values))}
    return {"dataset": "iris", "feature": feature, "groups": out}


def report_path(report_id):
    # Дозволені лише згенеровані файли у каталозі reports.
    root = Path(os.getenv("REPORT_DIR", "reports"))
    return root / (ReportInput(report_id=report_id).report_id + ".json")


@tool(args_schema=DatasetInput)
def dataset_summary(dataset: str) -> str:
    """Отримати реальні розміри, назви ознак, кількість видів і пропущених значень набору Iris."""
    try:
        return success({"dataset": dataset, "rows": int(IRIS.data.shape[0]),
                        "features": list(FEATURES), "feature_count": int(IRIS.data.shape[1]),
                        "species_count": len(SPECIES),
                        "species": {name: int((IRIS.target == i).sum()) for i, name in enumerate(SPECIES)},
                        "missing_values": int(np.isnan(IRIS.data).sum())})
    except Exception as exc:
        return error(exc)


@tool(args_schema=StatisticsInput)
def group_statistics(feature: str, species: str = "all") -> str:
    """Обчислити середнє, стандартне відхилення, мінімум та максимум реальних вимірювань Iris за видами."""
    try:
        return success(actual_statistics(feature, species))
    except Exception as exc:
        return error(exc)


@tool(args_schema=SaveReportInput)
def save_report(report_id: str, feature: str, species: str = "all") -> str:
    """Створити новий локальний JSON-звіт зі статистикою реальних вимірювань Iris. Не перезаписує наявні файли."""
    try:
        path = report_path(report_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"kind": "iris_analysis_report", "report_id": report_id,
                **actual_statistics(feature, species)}
        with path.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return success({"report_id": report_id, "path": str(path), "statistics": data})
    except Exception as exc:
        return error(exc)


@tool(args_schema=ReportInput)
def delete_report(report_id: str) -> str:
    """Ризикова дія: видалити лише локальний JSON-звіт Iris з указаним ID після підтвердження оператора."""
    try:
        path = report_path(report_id)
        if path.is_symlink() or not path.is_file():
            return error("Звіт не знайдено")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") != "iris_analysis_report" or data.get("report_id") != report_id:
            return error("Це не створений агентом звіт")
        path.unlink()
        return success({"report_id": report_id, "deleted": not path.exists()})
    except Exception as exc:
        return error(exc)


TOOLS = [dataset_summary, group_statistics, save_report, delete_report]
