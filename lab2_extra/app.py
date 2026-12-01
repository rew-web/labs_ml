import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
CRITERIA = {"gini": "Индекс Джини", "entropy": "Энтропия"}
FEATURE_NAMES = (
    "Длина чашелистика",
    "Ширина чашелистика",
    "Длина лепестка",
    "Ширина лепестка",
)


def train_model(max_depth, min_samples_leaf, criterion):
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, stratify=iris.target,
        random_state=RANDOM_STATE,
    )
    model = DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        criterion=criterion, random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return model, iris.target_names, y_test, predictions


def plot_results(model, classes, y_test, predictions):
    figure, (matrix_ax, importance_ax) = plt.subplots(
        1, 2, figsize=(10, 3.2), layout="constrained"
    )
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=classes, colorbar=False,
        cmap="Blues", ax=matrix_ax,
    )
    matrix_ax.set(
        title="Матрица ошибок", xlabel="Прогноз", ylabel="Истинный класс"
    )
    importance_ax.barh(FEATURE_NAMES, model.feature_importances_, color="#287895")
    importance_ax.invert_yaxis()
    importance_ax.set(
        title="Важность признаков", xlabel="Доля снижения неоднородности",
        xlim=(0, 1),
    )
    importance_ax.set_axisbelow(True)
    importance_ax.grid(axis="x", alpha=0.25)
    return figure


def main():
    st.set_page_config(page_title="Классификация ирисов", layout="centered")
    st.title("Классификация ирисов")
    st.caption(
        "Дерево решений · 150 объектов Iris · 112 для обучения, 38 для проверки"
    )

    with st.form("training", enter_to_submit=False):
        st.subheader("Гиперпараметры")
        depth_col, leaf_col, criterion_col = st.columns(3)
        max_depth = depth_col.number_input("Глубина дерева", 1, 8, 3)
        min_samples_leaf = leaf_col.number_input("Мин. объектов в листе", 1, 15, 1)
        criterion = criterion_col.selectbox(
            "Критерий разбиения", CRITERIA, format_func=CRITERIA.get,
        )
        submitted = st.form_submit_button("Обучить модель", type="primary")

    if not submitted:
        st.info("Задайте параметры и нажмите «Обучить модель».")
        return

    model, classes, y_test, predictions = train_model(
        max_depth, min_samples_leaf, criterion
    )
    st.subheader("Результаты на тестовой выборке")
    accuracy_col, f1_col, leaves_col = st.columns(3)
    accuracy_col.metric("Accuracy", f"{accuracy_score(y_test, predictions):.3f}")
    f1_col.metric("F1 macro", f"{f1_score(y_test, predictions, average='macro'):.3f}")
    leaves_col.metric("Листья дерева", model.get_n_leaves())
    figure = plot_results(model, classes, y_test, predictions)
    st.pyplot(figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
