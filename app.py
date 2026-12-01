import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
NUMERIC_LABELS = {
    "year": "Год выпуска",
    "km_driven": "Пробег, км",
    "mileage": "Топливная экономичность (число из датасета)",
    "engine": "Объём двигателя, см³",
    "max_power": "Мощность, bhp",
}
CATEGORY_LABELS = {
    "fuel": "Топливо",
    "seller_type": "Тип продавца",
    "transmission": "Коробка передач",
    "owner": "Предыдущие владельцы",
    "seats": "Количество мест",
}
SAMPLE = {
    "year": 2014, "km_driven": 75000, "fuel": "Diesel", "seller_type": "Individual",
    "transmission": "Manual", "owner": "First Owner", "mileage": 20.0,
    "engine": 1248, "max_power": 74.0, "seats": 5,
}


@st.cache_resource
def load_artifact():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "eda.csv")


def prepare_features(data, feature_names, categories):
    missing = [name for name in feature_names if name not in data.columns]
    if missing:
        raise ValueError(f"Отсутствуют столбцы: {', '.join(missing)}.")
    if data.empty:
        raise ValueError("Добавьте хотя бы одну строку с признаками.")

    features = data.loc[:, feature_names].copy()
    for name in feature_names:
        values = features[name].astype("string").str.strip().replace("", pd.NA)
        if name in NUMERIC_LABELS or name == "seats":
            # Match the notebook's treatment of columns that carry units.
            tokens = values
            if name in {"mileage", "engine", "max_power"}:
                tokens = values.str.split().str[0]
            numbers = pd.to_numeric(tokens, errors="coerce").astype(float)
            if (values.notna() & ~np.isfinite(numbers)).any():
                raise ValueError(f"В столбце {name} есть некорректное число.")
            if numbers.lt(0).any():
                raise ValueError(f"В столбце {name} есть отрицательное значение.")
            features[name] = numbers
        else:
            features[name] = values.to_numpy(dtype=object, na_value=np.nan)

        if name in categories:
            invalid = features[name].notna() & ~features[name].isin(categories[name])
            if invalid.any():
                examples = ", ".join(map(str, features.loc[invalid, name].unique()[:3]))
                raise ValueError(f"Неизвестные значения в {name}: {examples}.")
    return features


def show_eda(data):
    left, right = st.columns(2)
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.hist(data["selling_price"], bins=35, color="#2563a6")
    axis.set(xlabel="Цена в единицах датасета", ylabel="Количество автомобилей")
    left.pyplot(figure)
    left.caption("Распределение цен в обучающей выборке")
    plt.close(figure)

    variable = right.selectbox(
        "Признак по горизонтали",
        ["max_power", "year", "km_driven"],
        format_func=NUMERIC_LABELS.get,
    )
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.scatter(data[variable], data["selling_price"], s=10, alpha=0.25, color="#2563a6")
    axis.set(xlabel=NUMERIC_LABELS[variable], ylabel="Цена в единицах датасета")
    right.pyplot(figure)
    plt.close(figure)


def show_weights(pipeline, categories):
    preprocessor = pipeline.named_steps["preprocess"]
    weights = pd.Series(
        pipeline.named_steps["model"].coef_,
        index=[name.split("__", 1)[1] for name in preprocessor.get_feature_names_out()],
    )
    weights = weights.loc[weights.abs().sort_values().index]
    figure, axis = plt.subplots(figsize=(9, 8), layout="constrained")
    axis.barh(weights.index, weights, color=np.where(weights >= 0, "#2563a6", "#a84c34"))
    axis.axvline(0, color="gray", linewidth=1)
    axis.set_xlabel("Коэффициент в единицах цены")
    st.pyplot(figure)
    plt.close(figure)

    st.caption(
        "Числовой коэффициент показывает изменение прогноза при увеличении признака "
        "на одно стандартное отклонение при прочих равных. "
        "Категориальные коэффициенты это коэффициенты принадлежности к категории."
    )
    encoder = preprocessor.named_transformers_["cat"].named_steps["ohe"]
    baselines = [
        f"{name} = {values[index]}"
        for (name, values), index in zip(categories.items(), encoder.drop_idx_)
        if index is not None
    ]
    st.caption("Категирии · " + " · ".join(baselines))


def show_prediction(pipeline, feature_names, categories):
    mode = st.radio("Способ ввода", ["Один автомобиль", "CSV-файл"], horizontal=True)
    if mode == "Один автомобиль":
        with st.form("car"):
            numeric, categorical = st.columns(2)
            values = {
                name: numeric.number_input(label, min_value=0, value=SAMPLE[name])
                if isinstance(SAMPLE[name], int)
                else numeric.number_input(label, min_value=0.0, value=SAMPLE[name])
                for name, label in NUMERIC_LABELS.items()
            }
            for name, label in CATEGORY_LABELS.items():
                options = [int(value) for value in categories[name]] if name == "seats" else list(categories[name])
                values[name] = categorical.selectbox(label, options, index=options.index(SAMPLE[name]))
            submitted = st.form_submit_button("Предсказать цену")
        if not submitted:
            return
        data = pd.DataFrame([values])
    else:
        st.caption("Заголовки и порядок столбцов есть в шаблоне. Пустые значения заполнит пайплайн.")
        st.download_button(
            "Скачать пример CSV",
            pd.DataFrame([SAMPLE], columns=feature_names).to_csv(index=False),
            file_name="cars_example.csv",
            mime="text/csv",
        )
        upload = st.file_uploader("Загрузите CSV с разделителем-запятой", type="csv")
        if upload is None:
            return
        try:
            data = pd.read_csv(upload, keep_default_na=False)
        except (ValueError, UnicodeError) as error:
            st.error(f"Не удалось прочитать CSV. Проверьте разделитель и кодировку UTF-8. {error}")
            return

    try:
        features = prepare_features(data, feature_names, categories)
        prediction = pipeline.predict(features)
    except ValueError as error:
        st.error(str(error))
        return

    if mode == "Один автомобиль":
        st.metric("Прогноз цены в единицах датасета", f"{prediction[0]:,.0f}".replace(",", " "))
    else:
        results = data.assign(predicted_selling_price=prediction)
        st.dataframe(results, hide_index=True)
        st.download_button(
            "Скачать прогнозы",
            results.to_csv(index=False),
            file_name="cars_predictions.csv",
            mime="text/csv",
            on_click="ignore",
        )


def main():
    st.set_page_config(page_title="Цены автомобилей", layout="wide")
    st.title("Цены автомобилей")
    artifact = load_artifact()
    pipeline = artifact["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    categorical = preprocessor.named_transformers_["cat"]
    categories = dict(zip(categorical.feature_names_in_, categorical.named_steps["ohe"].categories_))

    predict, eda, weights = st.tabs(["Прогноз", "Анализ данных", "Коэффициенты"])
    with predict:
        show_prediction(pipeline, artifact["features"], categories)
    with eda:
        show_eda(load_eda())
    with weights:
        show_weights(pipeline, categories)


if __name__ == "__main__":
    main()
