from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import numpy as np


st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚗", layout="wide")


ROOT = Path(__file__).resolve().parent
RAW_COLUMNS = ["name", "year", "km_driven", "fuel", "seller_type",
               "transmission", "owner", "mileage", "engine", "max_power",
               "torque", "seats"]
CAT_COLUMNS = ["name", "fuel", "seller_type", "transmission", "owner", "seats"]
TARGET = "selling_price"
REFERENCE_YEAR = 2020


def parse_features(frame):
    """Match the original notebook's cleaning, including torque in Nm."""
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Отсутствуют столбцы: {', '.join(sorted(missing))}")
    df = frame[RAW_COLUMNS].copy()
    for col, suffixes in {
        "mileage": ("kmpl", "km/kg"),
        "engine": ("cc",),
        "max_power": ("bhp",),
    }.items():
        values = df[col].astype("string").str.lower().str.strip()
        for suffix in suffixes:
            values = values.str.removesuffix(suffix).str.strip()
        df[col] = pd.to_numeric(values, errors="coerce").astype(float)

    raw = df["torque"].astype("string").str.lower().str.replace(",", "", regex=False)
    numbers = raw.str.findall(r"\d+(?:\.\d+)?")
    df["max_torque_rpm"] = pd.to_numeric(numbers.str[1:].str[-1], errors="coerce").astype(float)
    df["torque"] = pd.to_numeric(numbers.str[0], errors="coerce").astype(float)
    df.loc[raw.str.contains("kgm", na=False), "torque"] *= 9.80665

    for col in ("year", "km_driven", "seats"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def prepare_features(parsed, medians, *, annual_mileage=True, age_squared=True):
    df = parsed.copy()
    for col, median in medians.items():
        df[col] = df[col].fillna(median)
    if df.isna().any().any():
        cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Пропущенные или неверные значения: {', '.join(cols)}")
    if not np.isfinite(df.select_dtypes(include="number").to_numpy()).all():
        raise ValueError("Числовые признаки должны быть конечными.")
    if (df["year"] > REFERENCE_YEAR).any() or (df["year"] < 1900).any():
        raise ValueError("Год выпуска должен быть в диапазоне 1900–2020 (границы модели).")
    if (df["km_driven"] < 0).any():
        raise ValueError("Пробег не может быть отрицательным.")
    for col in CAT_COLUMNS:
        if col != "seats":
            df[col] = df[col].astype(str).str.strip()
            if df[col].eq("").any():
                raise ValueError(f"Пустые значения в {col}")
    df["engine"] = df["engine"].astype(int)
    df["seats"] = df["seats"].astype(int)
    df["name"] = df["name"].str.split().str[0]
    age = REFERENCE_YEAR - df["year"]
    if annual_mileage:
        df["annual_mileage"] = df["km_driven"] / (age + 1)
    if age_squared:
        df["age_squared"] = age ** 2
    return df


def load_model(path=ROOT / "model.pickle"):
    # Load only the trusted, bundled model artifact, never a user-uploaded pickle.
    with open(path, "rb") as file:
        return pickle.load(file)


def predict(frame, artifact):
    if frame.empty:
        raise ValueError("Нет объектов для предсказания.")
    features = prepare_features(parse_features(frame), artifact["medians"], **artifact["feature_params"])
    features = features[artifact["feature_columns"]]
    return artifact["pipeline"].predict(features)


def coefficients(artifact):
    pipeline = artifact["pipeline"]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    weights = pipeline.named_steps["model"].coef_
    result = pd.DataFrame({"feature": names, "coefficient": weights})
    return result.assign(abs_coefficient=result.coefficient.abs()).sort_values("abs_coefficient", ascending=False)



@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    raw = pd.read_csv(ROOT / "data/cars_train.csv")
    return raw.drop_duplicates(subset=RAW_COLUMNS).reset_index(drop=True)


artifact = get_model()
data = get_data()
metrics = artifact["test_metrics"]
st.title("Оценка стоимости автомобиля")
st.caption("HSE · Линейная регрессия с L2-регуляризацией · Данные до 2020 года")
a, b, c = st.columns(3)
a.metric("Test R²", f"{metrics['r2']:.3f}")
b.metric("CV R²", f"{artifact['cv_r2']:.3f}")
c.metric("Ошибка ≤ 10%", f"{metrics['within_10_percent']:.1%}")
st.info("Модель обучена на исторических ценах и автомобилях до 2020 года. "
        "Результат — оценка в единицах цены исходного датасета (индийские рупии), "
        "не актуальная рыночная котировка.")

prediction_tab, eda_tab, weight_tab = st.tabs(["Прогноз", "Анализ данных", "Коэффициенты"])


def show_predictions(frame):
    try:
        values = predict(frame, artifact)
        result = frame.copy()
        result["predicted_price"] = values.round(2)
        if (values < 0).any():
            st.warning("Для некоторых объектов линейная модель дала отрицательную цену. "
                       "Это ограничение модели; такие результаты ненадёжны.")
        return result
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Не удалось выполнить предсказание: {exc}")
        return None


with prediction_tab:
    mode = st.radio("Способ ввода", ["Один автомобиль", "CSV-файл"], horizontal=True)
    if mode == "Один автомобиль":
        with st.form("car_form"):
            left, right = st.columns(2)
            with left:
                name = st.text_input("Марка или название", "Maruti Swift Dzire VDI")
                year = st.number_input("Год выпуска", 1900, 2020, 2015, 1)
                km = st.number_input("Пробег, км", min_value=0, value=60000, step=1000)
                fuel_options = sorted(data["fuel"].dropna().unique())
                fuel = st.selectbox("Топливо", fuel_options, index=fuel_options.index("Diesel"))
                seller_options = sorted(data["seller_type"].dropna().unique())
                seller = st.selectbox("Продавец", seller_options, index=seller_options.index("Individual"))
                transmission = st.selectbox("КПП", sorted(data["transmission"].dropna().unique()), index=1)
            with right:
                owner_options = sorted(data["owner"].dropna().unique())
                owner = st.selectbox("Владелец", owner_options, index=owner_options.index("First Owner"))
                mileage = st.number_input("Расход: км/л (км/кг для газового топлива)", min_value=0.0, value=20.0)
                engine = st.number_input("Объём двигателя, см³", min_value=1, value=1248)
                power = st.number_input("Мощность, bhp", min_value=0.0, value=74.0)
                torque = st.number_input("Крутящий момент, Н·м", min_value=0.0, value=190.0)
                rpm = st.number_input("Обороты максимального момента, об/мин", min_value=1, value=2000)
                seat_options = sorted(data["seats"].dropna().astype(int).unique().tolist())
                seats = st.selectbox("Количество мест", seat_options, index=seat_options.index(5))
            submitted = st.form_submit_button("Рассчитать стоимость", type="primary")
        if submitted:
            frame = pd.DataFrame([dict(name=name, year=year, km_driven=km, fuel=fuel,
                                       seller_type=seller, transmission=transmission, owner=owner,
                                       mileage=mileage, engine=engine, max_power=power,
                                       torque=f"{torque}Nm@ {rpm}rpm", seats=seats)])
            result = show_predictions(frame)
            if result is not None:
                st.metric("Предсказанная стоимость", f"₹ {result['predicted_price'].iloc[0]:,.0f}")
    else:
        st.write("Загрузите CSV со столбцами исходных признаков. Целевая переменная не требуется.")
        st.download_button("Скачать пример CSV", (ROOT / "data/example.csv").read_bytes(),
                           "example.csv", "text/csv")
        st.caption("Столбцы: " + ", ".join(RAW_COLUMNS))
        uploaded = st.file_uploader("CSV с автомобилями", type=["csv"])
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
            except (ValueError, UnicodeError) as exc:
                st.error(f"Ошибка чтения CSV: {exc}")
            else:
                result = show_predictions(frame)
                if result is not None:
                    st.success(f"Обработано объектов: {len(result)}")
                    st.dataframe(result, hide_index=True)
                    st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8"),
                                       "predictions.csv", "text/csv")

with eda_tab:
    st.subheader("Обучающая выборка после удаления дубликатов")
    st.caption(f"{len(data):,} автомобилей · 2020 год — точка отсчёта возраста")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(data[TARGET], bins=45, color="#4477aa")
        ax.set(xlabel="Цена, рупии", ylabel="Количество", title="Распределение цены")
        ax.ticklabel_format(style="plain", axis="x")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        age = 2020 - data["year"]
        ax.scatter(age, data[TARGET], s=6, alpha=.12, color="#4477aa")
        median = data.groupby("year")[TARGET].median().sort_index()
        ax.plot(2020 - median.index, median, "o-", color="#cc6677", label="Медиана")
        ax.set(xlabel="Возраст автомобиля, лет", ylabel="Цена", title="Цена и возраст")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(data["km_driven"], bins=45, color="#228833")
        ax.set(xlabel="Пробег, км", ylabel="Количество", title="Распределение пробега")
        ax.ticklabel_format(style="plain", axis="x")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.write("**Медианная цена по типу топлива**")
        st.bar_chart(data.groupby("fuel")[TARGET].median(), color="#4477aa")
    st.caption("Цена и пробег имеют правый хвост; зависимость медианной цены от возраста нелинейна.")

with weight_tab:
    st.subheader("Коэффициенты обученной Ridge")
    st.caption("Числовые признаки стандартизированы, OHE-признаки показывают вклад относительно базовой категории. "
               "Коэффициенты не доказывают причинность; сравнение dummy и числовых весов требует осторожности.")
    weights = coefficients(artifact)
    count = st.slider("Количество крупнейших по модулю коэффициентов", 5, len(weights), 15)
    top = weights.head(count).sort_values("abs_coefficient")
    fig, ax = plt.subplots(figsize=(9, max(4, count * .31)))
    colors = ["#228833" if w >= 0 else "#cc6677" for w in top["coefficient"]]
    ax.barh(top["feature"], top["coefficient"], color=colors)
    ax.axvline(0, color="grey", linewidth=.8)
    ax.set_xlabel("Коэффициент регрессии")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(weights[["feature", "coefficient"]], hide_index=True)
