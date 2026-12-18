import hashlib
import math
import re
from collections import Counter

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from tools import IRIS, FEATURES, SPECIES, success, error

# Документи ґрунтуються на фактичних метаданих Iris та визначеннях описової статистики.
DOCUMENTS = [
    ("dataset", f"Iris — набір вимірювань квіток, доступний через sklearn.datasets.load_iris. У завантаженому наборі {IRIS.data.shape[0]} спостережень і {IRIS.data.shape[1]} числові ознаки."),
    ("features", "Ознаки Iris: " + ", ".join(FEATURES) + ". Усі довжини і ширини вимірюються в сантиметрах."),
    ("labels", "Ціль Iris — категоріальна ознака виду квітки: " + ", ".join(SPECIES) + ". Для аналізу за групами вимірювання поділяються за цими мітками."),
    ("mean", "Середнє арифметичне обчислюється як сума значень, поділена на їх кількість. Воно характеризує центральний рівень вибірки, але не показує розкид."),
    ("std", "Стандартне відхилення (standard deviation) характеризує розкид значень навколо середнього. Для генеральної сукупності використовується квадратний корінь із середнього квадратів відхилень від середнього."),
    ("range", "Мінімум і максимум — найменше й найбільше значення ознаки. Розмах дорівнює різниці максимуму та мінімуму."),
    ("missing", "Пропущені значення перевіряють перед обчисленням статистик. Відсутні значення можуть впливати на кількість спостережень, тому їх варто явно враховувати."),
    ("grouping", "Групова статистика дозволяє порівнювати розподіл числової ознаки між категоріями. Для Iris можна порівняти середню довжину пелюстки між видами setosa, versicolor та virginica."),
    ("report", "JSON-звіт має містити назву набору, ознаку, кількість спостережень та обчислені статистики. Звіт не є вихідним датасетом; видалення звіту не змінює дані Iris."),
]


class SearchInput(BaseModel):
    query: str = Field(description="Довідковий запит про Iris або описову статистику")

    @field_validator("query")
    @classmethod
    def validate_query(cls, value):
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Запит мінімум 3 символи")
        return value


def embed(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    features = Counter()
    for word in words:
        if len(word) >= 3:
            features["w:" + word] += 2
            for size in (3, 4):
                for i in range(len(word)-size+1):
                    features["g:" + word[i:i+size]] += 1
    vector = [0.0]*1024
    for feature, count in features.items():
        digest = hashlib.sha256(feature.encode()).digest()
        vector[int.from_bytes(digest[:4], "little") % 1024] += (1+math.log(count)) * (1 if digest[4]%2 else -1)
    norm = math.sqrt(sum(x*x for x in vector)) or 1
    return [x/norm for x in vector]


def build_collection(path="chroma_db"):
    client = chromadb.PersistentClient(path=str(path))
    c = client.get_or_create_collection("iris_knowledge", embedding_function=None,
                                        metadata={"hnsw:space": "cosine"})
    if c.count() != len(DOCUMENTS):
        c.upsert(ids=[k for k,_ in DOCUMENTS], documents=[v for _,v in DOCUMENTS],
                 embeddings=[embed(v) for _,v in DOCUMENTS])
    return c


def make_search_knowledge(collection):
    @tool(args_schema=SearchInput)
    def search_knowledge(query: str) -> str:
        """Знайти три довідкові документи про Iris та визначення статистичних понять. Не використовувати замість обчислень."""
        try:
            result = collection.query(query_embeddings=[embed(query)], n_results=3)
            return success({"documents": [{"id": k, "text": t} for k,t in zip(result["ids"][0],result["documents"][0])]})
        except Exception as exc:
            return error(exc)
    return search_knowledge
