"""
ИАД-система: Анализ отклика потребителей на маркетинговые предложения
Тема 5: Интеллектуальная система для разработки опросников
         и сбора потребительских предпочтений
Автор: Габерман А.С., ФБИ-43

Источник данных: Customer Personality Analysis (marketing_campaign.csv),
открытый датасет о потребителях и их отклике на маркетинговые кампании.
Целевая переменная Response — откликнулся ли клиент на последнее предложение.
"""

import sqlite3
import os
import uuid
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# КОНСТАНТЫ
# ─────────────────────────────────────────────
DB_PATH = "survey_analytics.db"
CSV_PATH = "marketing_campaign.csv"
HOT_THRESHOLD = 0.65
WARM_THRESHOLD = 0.35

SEGMENTS = {
    "Горячий":  {"color": "#FF4B4B", "emoji": "🔥", "min": HOT_THRESHOLD,  "max": 1.0},
    "Тёплый":   {"color": "#FFA500", "emoji": "🌤",  "min": WARM_THRESHOLD, "max": HOT_THRESHOLD},
    "Холодный": {"color": "#4B9EFF", "emoji": "❄️",  "min": 0.0,            "max": WARM_THRESHOLD},
}

CATEGORICAL_COLS = ["Education", "Marital_Status"]
NUMERIC_COLS = ["Age", "Income", "Children", "Recency", "Total_Spent",
                "Total_Purchases", "NumWebVisitsMonth", "Prev_Accepted",
                "MntWines", "MntMeatProducts", "NumWebPurchases",
                "NumCatalogPurchases", "NumStorePurchases", "Complain"]
TARGET_COL = "Response"
ALL_FEATURES = CATEGORICAL_COLS + NUMERIC_COLS

FEATURE_LABELS = {
    "Education": "Образование", "Marital_Status": "Семейное положение",
    "Age": "Возраст", "Income": "Доход", "Children": "Кол-во детей",
    "Recency": "Давность покупки (дн.)", "Total_Spent": "Всего потрачено",
    "Total_Purchases": "Всего покупок", "NumWebVisitsMonth": "Визитов на сайт/мес",
    "Prev_Accepted": "Прошлых принятых кампаний", "MntWines": "Траты на вино",
    "MntMeatProducts": "Траты на мясо", "NumWebPurchases": "Покупок онлайн",
    "NumCatalogPurchases": "Покупок по каталогу", "NumStorePurchases": "Покупок в магазине",
    "Complain": "Были жалобы",
}

# ─────────────────────────────────────────────
# ПОДГОТОВКА CSV -> ФИЧЕРИНГ
# ─────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Очистка и формирование признаков из сырого marketing_campaign.csv."""
    df = df.copy()
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Age"] = 2014 - df["Year_Birth"]
    df["Total_Spent"] = df[["MntWines", "MntFruits", "MntMeatProducts",
                            "MntFishProducts", "MntSweetProducts", "MntGoldProds"]].sum(axis=1)
    df["Total_Purchases"] = df[["NumDealsPurchases", "NumWebPurchases",
                                "NumCatalogPurchases", "NumStorePurchases"]].sum(axis=1)
    df["Children"] = df["Kidhome"] + df["Teenhome"]
    df["Prev_Accepted"] = df[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3",
                              "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1)
    keep = ["ID"] + ALL_FEATURES + [TARGET_COL]
    return df[keep]

# ─────────────────────────────────────────────
# БАЗА ДАННЫХ
# ─────────────────────────────────────────────

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS clients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ext_id INTEGER,
            Education TEXT, Marital_Status TEXT,
            Age INTEGER, Income REAL, Children INTEGER, Recency INTEGER,
            Total_Spent REAL, Total_Purchases INTEGER, NumWebVisitsMonth INTEGER,
            Prev_Accepted INTEGER, MntWines REAL, MntMeatProducts REAL,
            NumWebPurchases INTEGER, NumCatalogPurchases INTEGER,
            NumStorePurchases INTEGER, Complain INTEGER,
            Response INTEGER,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT, accuracy REAL, f1_score REAL, roc_auc REAL,
            training_date TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS segment_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, client_id INTEGER, prob_response REAL,
            segment TEXT, model_used TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS survey_config (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            q1_text TEXT, q2_text TEXT, q3_text TEXT, q4_text TEXT, q5_text TEXT
        );
    """)
    cur.execute("SELECT COUNT(*) FROM survey_config")
    if cur.fetchone()[0] == 0:
        cur.execute("""
            INSERT INTO survey_config (id, q1_text, q2_text, q3_text, q4_text, q5_text)
            VALUES (1, ?, ?, ?, ?, ?)
        """, (
            "Насколько вы удовлетворены ассортиментом?",
            "Как часто вы совершаете покупки?",
            "Готовы ли вы рекомендовать нас знакомым?",
            "Интересны ли вам акции и спецпредложения?",
            "Планируете ли вы покупки в ближайший месяц?",
        ))
    conn.commit()
    conn.close()


def load_data_to_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM clients")
    if cur.fetchone()[0] == 0 and os.path.exists(CSV_PATH):
        raw = pd.read_csv(CSV_PATH, sep="\t")
        df = engineer_features(raw)
        insert_cols = ["ext_id"] + ALL_FEATURES + [TARGET_COL]
        placeholders = ", ".join("?" for _ in insert_cols)
        col_names = ", ".join(insert_cols)
        for _, row in df.iterrows():
            vals = [int(row["ID"])] + [row[c] for c in ALL_FEATURES] + [int(row[TARGET_COL])]
            cur.execute(f"INSERT INTO clients ({col_names}) VALUES ({placeholders})", vals)
        conn.commit()
    conn.close()


def get_data_from_db():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM clients", conn)
    conn.close()
    return df


def add_client(record: dict):
    conn = sqlite3.connect(DB_PATH)
    cols = ALL_FEATURES + [TARGET_COL]
    placeholders = ", ".join("?" for _ in cols)
    conn.execute(f"INSERT INTO clients ({', '.join(cols)}) VALUES ({placeholders})",
                 tuple(record[c] for c in cols))
    conn.commit()
    conn.close()


def get_survey_config():
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute(
        "SELECT q1_text, q2_text, q3_text, q4_text, q5_text FROM survey_config WHERE id=1"
    ).fetchone()
    conn.close()
    return list(row) if row else ["", "", "", "", ""]


def save_survey_config(texts):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""UPDATE survey_config
        SET q1_text=?, q2_text=?, q3_text=?, q4_text=?, q5_text=? WHERE id=1""",
        tuple(texts))
    conn.commit()
    conn.close()


def save_metrics_to_db(model_name, accuracy, f1, roc_auc):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""INSERT INTO model_metrics (model_name, accuracy, f1_score, roc_auc)
        VALUES (?,?,?,?)""", (model_name, accuracy, f1, roc_auc))
    conn.commit()
    conn.close()


def save_segments_to_db(session_id, results_df, model_name):
    conn = sqlite3.connect(DB_PATH)
    for _, row in results_df.iterrows():
        conn.execute("""INSERT INTO segment_results
            (session_id, client_id, prob_response, segment, model_used)
            VALUES (?,?,?,?,?)""",
            (session_id, int(row["id"]), float(row["prob_response"]),
             row["segment"], model_name))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────
# ML
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def prepare_features(df: pd.DataFrame):
    df2 = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df2[col] = le.fit_transform(df2[col].astype(str))
        encoders[col] = le
    X = df2[ALL_FEATURES].values
    y = df2[TARGET_COL].astype(int).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test, scaler, encoders, df2


@st.cache_data(show_spinner=False)
def train_all_models(df: pd.DataFrame):
    X_train, X_test, y_train, y_test, scaler, encoders, df2 = prepare_features(df)
    models = {
        "Логистическая регрессия": LogisticRegression(max_iter=1000, random_state=42,
                                                      class_weight="balanced"),
        "Дерево решений": DecisionTreeClassifier(max_depth=6, random_state=42,
                                                 class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12,
                                                random_state=42, n_jobs=-1,
                                                class_weight="balanced"),
    }
    metrics, trained = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics[name] = {
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "F1-score": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        }
        trained[name] = model
    return trained, metrics, X_train, X_test, y_train, y_test, scaler, encoders, df2


def get_feature_importance(model, model_name):
    if model_name in ("Random Forest", "Дерево решений"):
        return model.feature_importances_
    elif model_name == "Логистическая регрессия":
        return np.abs(model.coef_[0])
    return np.zeros(len(ALL_FEATURES))


def classify_segment(prob: float) -> str:
    if prob >= HOT_THRESHOLD:
        return "Горячий"
    elif prob >= WARM_THRESHOLD:
        return "Тёплый"
    return "Холодный"


# ─────────────────────────────────────────────
# ВИЗУАЛИЗАЦИЯ
# ─────────────────────────────────────────────

def plot_feature_importance(importances, title="Важность признаков", top=12):
    labels = [FEATURE_LABELS.get(c, c) for c in ALL_FEATURES]
    idx = np.argsort(importances)[-top:]
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(idx)))
    ax.barh([labels[i] for i in idx], importances[idx], color=colors)
    ax.set_xlabel("Важность"); ax.set_title(title); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return fig


def plot_segments_pie(seg_counts):
    labels = [l for l in seg_counts if seg_counts[l] > 0]
    sizes = [seg_counts[l] for l in labels]
    colors = [SEGMENTS[l]["color"] for l in labels]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(sizes, labels=[f"{SEGMENTS[l]['emoji']} {l}" for l in labels],
           colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("Распределение по сегментам"); plt.tight_layout()
    return fig


def plot_confusion(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Нет отклика", "Отклик"],
                yticklabels=["Нет отклика", "Отклик"], ax=ax)
    ax.set_title(f"Матрица ошибок: {model_name}")
    ax.set_ylabel("Истинный класс"); ax.set_xlabel("Предсказанный класс")
    plt.tight_layout()
    return fig


def plot_prob_distribution(probs):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(probs, bins=30, color="#4B9EFF", edgecolor="white", alpha=0.85)
    ax.axvline(HOT_THRESHOLD, color="#FF4B4B", linestyle="--", label=f"Горячий ≥{HOT_THRESHOLD}")
    ax.axvline(WARM_THRESHOLD, color="#FFA500", linestyle="--", label=f"Тёплый ≥{WARM_THRESHOLD}")
    ax.set_xlabel("Вероятность отклика"); ax.set_ylabel("Количество")
    ax.set_title("Распределение вероятностей отклика"); ax.legend()
    plt.tight_layout()
    return fig


def plot_metrics_bar(metrics_dict):
    models = list(metrics_dict.keys())
    metric_names = ["Accuracy", "F1-score", "ROC-AUC"]
    x = np.arange(len(models)); width = 0.25
    colors = ["#4B9EFF", "#FFA500", "#2ECC71"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (m, c) in enumerate(zip(metric_names, colors)):
        vals = [metrics_dict[mdl][m] for mdl in models]
        bars = ax.bar(x + i * width, vals, width, label=m, color=c, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width); ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(0, 1.1); ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение метрик моделей"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# STREAMLIT UI
# ─────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Анализ потребительских предпочтений",
                       page_icon="📊", layout="wide")
    init_db()
    load_data_to_db()
    raw_df = get_data_from_db()

    if len(raw_df) == 0:
        st.error(f"Файл данных {CSV_PATH} не найден. Поместите его рядом с app.py.")
        st.stop()

    with st.spinner("Обучение моделей..."):
        (trained_models, metrics_dict, X_train, X_test,
         y_train, y_test, scaler, encoders, df_enc) = train_all_models(raw_df)

    st.title("📊 Система анализа отклика потребителей на маркетинговые предложения")
    st.caption("ФБИ-43 · Габерман А.С. · ИАД-система · Тема 5 · Датасет: Customer Personality Analysis")
    st.divider()

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏠 Обзор данных", "📈 Метрики моделей", "🔥 Сегментация",
        "🔍 Важность признаков", "✏️ Конструктор опроса", "🗄️ База данных",
    ])

    # TAB 1
    with tab1:
        st.subheader("Обзор набора данных Customer Personality Analysis")
        st.caption("Открытый датасет о потребителях розничной компании и их отклике "
                   "на маркетинговые кампании. Целевая переменная Response — "
                   "откликнулся ли клиент на последнее предложение.")
        n_yes = int((raw_df["Response"] == 1).sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Всего записей", len(raw_df))
        c2.metric("Откликнулись", n_yes)
        c3.metric("Не откликнулись", len(raw_df) - n_yes)
        c4.metric("Доля отклика", f"{n_yes/len(raw_df)*100:.1f}%")
        st.markdown("#### Первые строки датасета")
        st.dataframe(raw_df.head(10), use_container_width=True)
        col_l, col_r = st.columns(2)
        with col_l:
            fig, ax = plt.subplots(figsize=(5, 3))
            raw_df["Response"].value_counts().sort_index().plot(kind="bar", ax=ax,
                color=["#4B9EFF", "#FF4B4B"], edgecolor="white")
            ax.set_title("Баланс классов"); ax.set_ylabel("Кол-во")
            ax.set_xticklabels(["Нет отклика", "Отклик"], rotation=0)
            ax.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)
        with col_r:
            fig, ax = plt.subplots(figsize=(5, 3))
            raw_df.groupby("Education")["Response"].mean().sort_values().plot(
                kind="barh", ax=ax, color="#2ECC71", edgecolor="white")
            ax.set_title("Доля отклика по образованию"); ax.set_xlabel("Доля отклика")
            ax.grid(axis="x", alpha=0.3); plt.tight_layout(); st.pyplot(fig)
        col_l2, col_r2 = st.columns(2)
        with col_l2:
            fig, ax = plt.subplots(figsize=(5, 3))
            raw_df.groupby("Prev_Accepted")["Response"].mean().plot(kind="bar", ax=ax,
                color="#9B59B6", edgecolor="white")
            ax.set_title("Отклик vs прошлые принятые кампании")
            ax.set_ylabel("Доля отклика"); ax.set_xlabel("Прошлых принятых")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
            plt.tight_layout(); st.pyplot(fig)
        with col_r2:
            fig, ax = plt.subplots(figsize=(5, 3))
            bins = pd.cut(raw_df["Income"], bins=[0,30000,60000,90000,200000])
            raw_df.groupby(bins, observed=True)["Response"].mean().plot(kind="bar", ax=ax,
                color="#FFA500", edgecolor="white")
            ax.set_title("Отклик по уровню дохода"); ax.set_ylabel("Доля отклика")
            ax.set_xticklabels(["<30k","30-60k","60-90k",">90k"], rotation=0)
            plt.tight_layout(); st.pyplot(fig)

    # TAB 2
    with tab2:
        st.subheader("Метрики качества моделей")
        if "metrics_saved" not in st.session_state:
            for mname, mvals in metrics_dict.items():
                save_metrics_to_db(mname, mvals["Accuracy"], mvals["F1-score"], mvals["ROC-AUC"])
            st.session_state["metrics_saved"] = True
        metrics_df = pd.DataFrame(metrics_dict).T.reset_index().rename(columns={"index": "Модель"})
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.pyplot(plot_metrics_bar(metrics_dict))
        st.markdown("#### Матрицы ошибок")
        sel_model_cm = st.selectbox("Выберите модель", list(trained_models.keys()), key="cm_sel")
        y_pred_cm = trained_models[sel_model_cm].predict(X_test)
        col_a, col_b = st.columns(2)
        with col_a:
            st.pyplot(plot_confusion(y_test, y_pred_cm, sel_model_cm))
        with col_b:
            st.text("Отчёт классификации:")
            st.code(classification_report(y_test, y_pred_cm,
                    target_names=["Нет отклика", "Отклик"]))

    # TAB 3
    with tab3:
        st.subheader("Сегментация потребителей по вероятности отклика")
        col_m, col_top = st.columns([1, 2])
        with col_m:
            sel_model_seg = st.selectbox("Модель для сегментации",
                                         list(trained_models.keys()), key="seg_sel")
        with col_top:
            top_n = st.slider("Топ-N потребителей", 10, 100, 30, key="topn")
        model_seg = trained_models[sel_model_seg]
        X_all_sc = scaler.transform(df_enc[ALL_FEATURES].values)
        probs = model_seg.predict_proba(X_all_sc)[:, 1]
        seg_df = pd.DataFrame({
            "id": df_enc["id"].values,
            "Age": raw_df["Age"].values, "Income": raw_df["Income"].values,
            "Education": raw_df["Education"].values,
            "Total_Spent": raw_df["Total_Spent"].values,
            "prob_response": probs,
            "segment": [classify_segment(p) for p in probs],
        }).sort_values("prob_response", ascending=False).reset_index(drop=True)
        if st.button("💾 Сохранить результаты сегментации в БД"):
            session_id = str(uuid.uuid4())[:8]
            save_segments_to_db(session_id, seg_df, sel_model_seg)
            st.success(f"Сохранено! Сессия: {session_id}")
        seg_counts = seg_df["segment"].value_counts().reindex(
            ["Горячий", "Тёплый", "Холодный"], fill_value=0)
        c1, c2, c3 = st.columns(3)
        for col, seg_name in zip([c1, c2, c3], ["Горячий", "Тёплый", "Холодный"]):
            info = SEGMENTS[seg_name]
            col.metric(f"{info['emoji']} {seg_name}", f"{seg_counts[seg_name]} чел.",
                       f"{seg_counts[seg_name]/len(seg_df)*100:.1f}%")
        col_pie, col_hist = st.columns(2)
        with col_pie:
            st.pyplot(plot_segments_pie(seg_counts.to_dict()))
        with col_hist:
            st.pyplot(plot_prob_distribution(probs))
        st.markdown(f"#### 🔥 Топ-{top_n} «горячих» потребителей")
        top_df = seg_df.head(top_n).copy()
        top_df["prob_response"] = top_df["prob_response"].round(4)
        def color_segment(val):
            cm = {"Горячий": "#FFCCCC", "Тёплый": "#FFE5B4", "Холодный": "#CCE0FF"}
            return f"background-color: {cm.get(val, '')}"
        st.dataframe(top_df.style.map(color_segment, subset=["segment"]),
                     use_container_width=True, hide_index=True)
        st.download_button("⬇️ Экспорт всех сегментов (CSV)",
                           seg_df.to_csv(index=False).encode("utf-8"),
                           "segments.csv", "text/csv")

    # TAB 4
    with tab4:
        st.subheader("Важность признаков — скрытые тенденции")
        st.info("Важность признаков показывает, какие факторы наиболее сильно влияют "
                "на вероятность отклика клиента. Это и есть «скрытые тенденции» в "
                "потребительском поведении, выявляемые ИАД-системой.")
        sel_model_fi = st.selectbox("Модель", list(trained_models.keys()), key="fi_sel")
        model_fi = trained_models[sel_model_fi]
        importances = get_feature_importance(model_fi, sel_model_fi)
        col_fi1, col_fi2 = st.columns(2)
        with col_fi1:
            st.pyplot(plot_feature_importance(importances,
                      title=f"Важность признаков: {sel_model_fi}"))
        with col_fi2:
            fi_df = pd.DataFrame({
                "Признак": [FEATURE_LABELS.get(c, c) for c in ALL_FEATURES],
                "Важность": np.round(importances, 5),
            }).sort_values("Важность", ascending=False).reset_index(drop=True)
            fi_df.index += 1
            st.dataframe(fi_df, use_container_width=True)
        top3 = fi_df.head(3)
        st.markdown("#### 💡 Интерпретация топ-3 признаков")
        for _, row in top3.iterrows():
            st.markdown(f"- **{row['Признак']}** (важность `{row['Важность']}`) — "
                        f"один из ключевых факторов, влияющих на отклик клиента.")
        if sel_model_fi == "Дерево решений":
            st.markdown("#### Правила дерева решений (глубина ≤ 3)")
            st.code(export_text(model_fi, feature_names=ALL_FEATURES, max_depth=3))

    # TAB 5: КОНСТРУКТОР
    with tab5:
        st.subheader("Конструктор опросника и ввод новых ответов")
        st.caption("Маркетолог может настроить вопросы анкеты и добавить ответы "
                   "нового респондента в базу данных.")
        st.markdown("#### 1. Настройка вопросов опросника")
        cfg = get_survey_config()
        with st.form("survey_config_form"):
            q1 = st.text_input("Вопрос 1", value=cfg[0])
            q2 = st.text_input("Вопрос 2", value=cfg[1])
            q3 = st.text_input("Вопрос 3", value=cfg[2])
            q4 = st.text_input("Вопрос 4", value=cfg[3])
            q5 = st.text_input("Вопрос 5", value=cfg[4])
            if st.form_submit_button("💾 Сохранить вопросы"):
                save_survey_config([q1, q2, q3, q4, q5])
                st.success("Конфигурация опросника сохранена в БД (таблица survey_config).")
        st.divider()
        st.markdown("#### 2. Добавить ответ нового респондента")
        with st.form("new_client_form"):
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                education = st.selectbox("Образование", sorted(raw_df["Education"].unique()))
                marital = st.selectbox("Семейное положение", sorted(raw_df["Marital_Status"].unique()))
                age = st.number_input("Возраст", 18, 100, 40)
                income = st.number_input("Доход", 0, 200000, 50000, step=1000)
                children = st.number_input("Кол-во детей", 0, 5, 0)
            with cc2:
                recency = st.number_input("Давность покупки (дн.)", 0, 100, 30)
                total_spent = st.number_input("Всего потрачено", 0, 5000, 600)
                total_purch = st.number_input("Всего покупок", 0, 50, 15)
                web_visits = st.number_input("Визитов на сайт/мес", 0, 20, 5)
                prev_acc = st.number_input("Прошлых принятых кампаний", 0, 5, 0)
            with cc3:
                mnt_wines = st.number_input("Траты на вино", 0, 2000, 300)
                mnt_meat = st.number_input("Траты на мясо", 0, 2000, 150)
                web_p = st.number_input("Покупок онлайн", 0, 30, 4)
                cat_p = st.number_input("Покупок по каталогу", 0, 30, 2)
                store_p = st.number_input("Покупок в магазине", 0, 30, 5)
            complain = st.checkbox("Были жалобы")
            target = st.radio("Откликнулся ли клиент?", [0, 1],
                              format_func=lambda x: "Да" if x else "Нет", horizontal=True)
            if st.form_submit_button("➕ Добавить респондента в БД"):
                record = {
                    "Education": education, "Marital_Status": marital, "Age": int(age),
                    "Income": float(income), "Children": int(children), "Recency": int(recency),
                    "Total_Spent": float(total_spent), "Total_Purchases": int(total_purch),
                    "NumWebVisitsMonth": int(web_visits), "Prev_Accepted": int(prev_acc),
                    "MntWines": float(mnt_wines), "MntMeatProducts": float(mnt_meat),
                    "NumWebPurchases": int(web_p), "NumCatalogPurchases": int(cat_p),
                    "NumStorePurchases": int(store_p), "Complain": int(complain),
                    "Response": int(target),
                }
                add_client(record)
                st.success("Респондент добавлен в таблицу clients!")
                st.info("Нажмите кнопку ниже, чтобы переобучить модели на обновлённых данных.")
        if st.button("🔄 Переобучить модели на обновлённых данных"):
            st.cache_data.clear()
            st.session_state.pop("metrics_saved", None)
            st.success("Кеш очищен. Модели переобучатся при следующем действии.")
            st.rerun()

    # TAB 6
    with tab6:
        st.subheader("Структура и содержимое базы данных SQLite")
        st.caption(f"Файл: `{DB_PATH}`")
        tables = {
            "clients": "Ответы клиентов (из датасета Customer Personality Analysis)",
            "model_metrics": "Метрики качества обученных моделей",
            "segment_results": "Результаты сегментации по сессиям",
            "survey_config": "Конфигурация вопросов опросника",
        }
        sel_table = st.selectbox("Таблица", list(tables.keys()))
        st.caption(tables[sel_table])
        conn = sqlite3.connect(DB_PATH)
        tbl_df = pd.read_sql(f"SELECT * FROM {sel_table} LIMIT 50", conn)
        conn.close()
        st.dataframe(tbl_df, use_container_width=True)
        with st.expander("📋 ER-схема базы данных"):
            st.code("""
clients               model_metrics          segment_results
─────────────────     ──────────────────     ────────────────────
id (PK)               id (PK)                id (PK)
ext_id                model_name             session_id
Education, Marital    accuracy               client_id (FK)
Age, Income           f1_score               prob_response
Children, Recency     roc_auc                segment
Total_Spent ...       training_date          model_used
Prev_Accepted                                created_at
Response (целевая)    survey_config
created_at            ──────────────────
                      id (PK), q1_text..q5_text
""")
    st.divider()
    st.caption("© Габерман А.С., ФБИ-43 · НГТУ · 2026 · ИАД-система «Анализ потребительских предпочтений»")


if __name__ == "__main__":
    main()
