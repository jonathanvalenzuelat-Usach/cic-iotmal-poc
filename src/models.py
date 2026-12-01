"""Definiciones de modelos de clasificación comparados en el PoC."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def get_models(random_state: int = 42) -> dict:
    """Construye modelos reproducibles para la clasificación binaria.

    Los modelos se devuelven con nombres cortos para identificar sus métricas.
    Regresión logística y KNN requieren escalar sus variables; el escalador se
    incluye en un Pipeline para que se ajuste solo con los datos de cada fold.
    ``class_weight="balanced"`` compensa clases con tamaños diferentes en los
    modelos que admiten ese parámetro.
    """
    return {
        # Regresión logística sirve como línea base lineal. La estandarización
        # evita que las unidades o magnitudes de las variables dominen el ajuste.
        "logistic": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        # Árbol único: alternativa interpretable, limitada en profundidad para
        # reducir el sobreajuste y ponderada frente al desbalance de clases.
        "decision_tree": DecisionTreeClassifier(
            max_depth=12, class_weight="balanced", random_state=random_state
        ),
        # Bosque aleatorio: combina árboles para obtener una referencia no
        # lineal más robusta. n_jobs=-1 usa los núcleos disponibles.
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        # K vecinos calcula distancias entre observaciones, por lo que también
        # necesita escalar las variables antes de medirlas.
        "knn": Pipeline([
            ("scale", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
        ]),
    }
