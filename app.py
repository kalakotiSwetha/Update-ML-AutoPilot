import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")

# ---------- colours used everywhere ----------
BLUE = "#3b82f6"
ORANGE = "#f59e0b"
GREEN = "#10b981"
PURPLE = "#8b5cf6"
PINK = "#ec4899"
COLORS = [BLUE, ORANGE, GREEN, PURPLE, PINK]

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #f5f7fb; }}
    [data-testid="stSidebar"] {{ background: linear-gradient(180deg,#111827,#1f2937); }}
    [data-testid="stSidebar"] * {{ color: #e5e7eb; }}
    .banner {{
        background: linear-gradient(90deg, {BLUE}, {PURPLE}, {PINK});
        padding: 22px 28px; border-radius: 14px; color: white; margin-bottom: 18px;
    }}
    .banner h1 {{ margin: 0; font-size: 32px; color: white; }}
    .banner p {{ margin: 4px 0 0 0; opacity: 0.9; }}
    .card {{
        padding: 16px 18px; border-radius: 12px; color: white;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12); text-align: center;
    }}
    .card h2 {{ margin: 0; font-size: 28px; color: white; }}
    .card span {{ font-size: 14px; opacity: 0.9; }}
    .good {{ background:#d1fae5; border-left:6px solid {GREEN}; padding:12px 16px;
             border-radius:8px; color:#065f46; margin:8px 0; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(title, value, color):
    """Small coloured box that shows one number."""
    st.markdown(
        f'<div class="card" style="background:{color}"><span>{title}</span><h2>{value}</h2></div>',
        unsafe_allow_html=True,
    )


def make_sample_data(n=1000):
    """Fake credit data so the app can be tried without uploading anything."""
    rng = np.random.default_rng(42)
    age = rng.integers(21, 65, n)
    income = (age * 1500 + rng.normal(30000, 15000, n)).clip(15000, 150000).round()
    loan = (income * rng.uniform(0.05, 0.25, n)).round()
    gender = rng.choice(["Male", "Female"], n)
    score = (loan / income) * 3 - (age / 100) + rng.normal(0, 0.3, n)
    default = np.where(score > np.percentile(score, 72), "Yes", "No")
    df = pd.DataFrame({"age": age, "gender": gender, "income": income,
                       "loan_amount": loan, "default": default})
    # put some holes in the data so the cleaning step has work to do
    for col in ["income", "age"]:
        df.loc[rng.choice(n, 25, replace=False), col] = np.nan
    return df


# ---------- session state ----------
steps = ["1. Upload Dataset", "2. Data Overview & EDA", "3. Data Cleaning",
         "4. Preprocessing", "5. Train-Test Split", "6. Model Selection",
         "7. Model Optimization", "8. Results & Download"]

defaults = {"df": None, "clean": None, "X": None, "y": None, "target": None,
            "split": None, "model": None, "model_name": None, "base_scores": None,
            "best_params": None, "best_model": None}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
ss = st.session_state

# ---------- sidebar ----------
st.sidebar.markdown("## 🤖 ML AutoPilot")
st.sidebar.caption("Automate • Explore • Predict")
page = st.sidebar.radio("Workflow", steps)

done = [ss.df is not None, ss.df is not None, ss.clean is not None, ss.X is not None,
        ss.split is not None, ss.model is not None, ss.best_model is not None,
        ss.best_model is not None]
st.sidebar.markdown("---")
for name, ok in zip(steps, done):
    st.sidebar.write(("✅ " if ok else "⬜ ") + name)
st.sidebar.info("💡 Smart tip: use cross-validation for more reliable results!")

st.markdown(
    '<div class="banner"><h1>Machine Learning Automation</h1>'
    "<p>From data to prediction in just a few clicks!</p></div>",
    unsafe_allow_html=True,
)

# ---------- 1. upload ----------
if page == steps[0]:
    st.subheader("📂 Upload your dataset")
    file = st.file_uploader("Choose a CSV file", type="csv")
    if file is not None:
        ss.df = pd.read_csv(file)
        ss.clean = None
    if st.button("Use sample credit data instead"):
        ss.df = make_sample_data()
        ss.clean = None

    if ss.df is not None:
        st.markdown('<div class="good">✔ Dataset loaded successfully!</div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            card("Rows", f"{ss.df.shape[0]:,}", BLUE)
        with c2:
            card("Columns", ss.df.shape[1], PURPLE)
        with c3:
            card("Missing cells", int(ss.df.isna().sum().sum()), ORANGE)
        st.write("")
        st.dataframe(ss.df.head(), use_container_width=True)

# every page after upload needs data
elif ss.df is None:
    st.warning("Please upload a dataset first (step 1).")

# ---------- 2. overview + EDA ----------
elif page == steps[1]:
    df = ss.df
    st.subheader("📊 Data overview")
    tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Missing values"])
    with tab1:
        st.dataframe(df.head(20), use_container_width=True)
    with tab2:
        st.dataframe(df.describe(include="all").T, use_container_width=True)
    with tab3:
        missing = df.isna().sum().reset_index()
        missing.columns = ["column", "missing"]
        st.dataframe(missing, use_container_width=True)

    st.subheader("🔍 Exploratory data analysis")
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    e1, e2, e3 = st.tabs(["Histogram", "Scatter", "Category counts"])
    with e1:
        if num_cols:
            col = st.selectbox("Column", num_cols, key="hist_col")
            st.plotly_chart(px.histogram(df, x=col, nbins=30, color_discrete_sequence=[BLUE]),
                            use_container_width=True)
        else:
            st.info("No numeric columns.")
    with e2:
        if len(num_cols) >= 2:
            x = st.selectbox("X axis", num_cols, key="sc_x")
            y = st.selectbox("Y axis", num_cols, index=1, key="sc_y")
            colour = st.selectbox("Colour by", [None] + cat_cols, key="sc_c")
            st.plotly_chart(px.scatter(df, x=x, y=y, color=colour,
                                       color_discrete_sequence=COLORS),
                            use_container_width=True)
        else:
            st.info("Need at least two numeric columns.")
    with e3:
        if cat_cols:
            col = st.selectbox("Column", cat_cols, key="cat_col")
            counts = df[col].value_counts().reset_index()
            counts.columns = [col, "count"]
            st.plotly_chart(px.pie(counts, names=col, values="count", hole=0.5,
                                   color_discrete_sequence=COLORS),
                            use_container_width=True)
        else:
            st.info("No text columns.")

# ---------- 3. cleaning ----------
elif page == steps[2]:
    st.subheader("🧹 Data cleaning")
    df = ss.df.copy()

    drop_cols = st.multiselect("Columns to drop", df.columns)
    num_fill = st.selectbox("Fill missing numbers with", ["mean", "median", "zero", "drop rows"])
    cat_fill = st.selectbox("Fill missing text with", ["most frequent", "Unknown", "drop rows"])
    remove_dupes = st.checkbox("Remove duplicate rows", value=True)

    if st.button("Apply cleaning"):
        df = df.drop(columns=drop_cols)
        num = df.select_dtypes(include="number").columns
        cat = df.select_dtypes(exclude="number").columns

        if num_fill == "mean":
            df[num] = df[num].fillna(df[num].mean())
        elif num_fill == "median":
            df[num] = df[num].fillna(df[num].median())
        elif num_fill == "zero":
            df[num] = df[num].fillna(0)
        else:
            df = df.dropna(subset=num)

        if cat_fill == "most frequent":
            for c in cat:
                if df[c].isna().any():
                    df[c] = df[c].fillna(df[c].mode()[0])
        elif cat_fill == "Unknown":
            df[cat] = df[cat].fillna("Unknown")
        else:
            df = df.dropna(subset=cat)

        if remove_dupes:
            df = df.drop_duplicates()

        ss.clean = df.reset_index(drop=True)
        # anything built from the old data is out of date now
        ss.X = ss.y = ss.split = ss.model = ss.best_model = None
        st.success(f"Done! {ss.clean.shape[0]} rows and {ss.clean.shape[1]} columns left.")

    if ss.clean is not None:
        st.dataframe(ss.clean.head(), use_container_width=True)

# ---------- 4. preprocessing ----------
elif page == steps[3]:
    st.subheader("⚙️ Preprocessing")
    if ss.clean is None:
        st.warning("Run the cleaning step first.")
    else:
        df = ss.clean.copy()
        target = st.selectbox("Target column (what we want to predict)", df.columns,
                              index=len(df.columns) - 1)
        scale = st.checkbox("Scale numeric features (StandardScaler)", value=True)

        if df[target].nunique() > 20:
            st.error("This target has too many different values for classification. "
                     "Pick a column with a few classes.")
        elif st.button("Prepare data"):
            y = df[target]
            X = df.drop(columns=[target])

            # turn text columns into numbers
            for c in X.select_dtypes(exclude="number").columns:
                X[c] = LabelEncoder().fit_transform(X[c].astype(str))
            if y.dtype == "object":
                y = pd.Series(LabelEncoder().fit_transform(y.astype(str)), name=target)

            if scale:
                X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)

            ss.X, ss.y, ss.target = X, y, target
            ss.split = ss.model = ss.best_model = None
            st.success("Features and target are ready.")
            st.dataframe(X.head(), use_container_width=True)

# ---------- 5. split ----------
elif page == steps[4]:
    st.subheader("✂️ Train-test split")
    if ss.X is None:
        st.warning("Finish preprocessing first.")
    else:
        test_pct = st.slider("Test size (%)", 10, 50, 20, step=5)
        seed = st.number_input("Random seed", value=42, step=1)
        if st.button("Split data"):
            X_train, X_test, y_train, y_test = train_test_split(
                ss.X, ss.y, test_size=test_pct / 100, random_state=int(seed))
            ss.split = (X_train, X_test, y_train, y_test)
            ss.model = ss.best_model = None
        if ss.split is not None:
            c1, c2 = st.columns(2)
            with c1:
                card("Training rows", len(ss.split[0]), GREEN)
            with c2:
                card("Test rows", len(ss.split[1]), ORANGE)

# ---------- 6. model selection ----------
elif page == steps[5]:
    st.subheader("🧠 Model selection")
    if ss.split is None:
        st.warning("Split the data first.")
    else:
        name = st.selectbox("Algorithm", ["Random Forest", "Logistic Regression",
                                          "Decision Tree", "KNN"])
        if name == "Random Forest":
            n_trees = st.number_input("Number of trees", 10, 500, 100, step=10)
            model = RandomForestClassifier(n_estimators=int(n_trees), random_state=42)
        elif name == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)
        elif name == "Decision Tree":
            depth = st.number_input("Max depth", 1, 30, 5)
            model = DecisionTreeClassifier(max_depth=int(depth), random_state=42)
        else:
            k = st.number_input("Neighbours (k)", 1, 30, 5)
            model = KNeighborsClassifier(n_neighbors=int(k))

        if st.button("▶ Train model"):
            X_train, X_test, y_train, y_test = ss.split
            with st.spinner("Training..."):
                model.fit(X_train, y_train)
            pred = model.predict(X_test)
            ss.model, ss.model_name = model, name
            ss.best_model = None
            ss.base_scores = {
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0),
            }

        if ss.base_scores is not None and ss.model is not None:
            st.markdown('<div class="good">Training completed!</div>', unsafe_allow_html=True)
            cols = st.columns(4)
            for col, (metric, value), colr in zip(cols, ss.base_scores.items(), COLORS):
                with col:
                    card(metric, f"{value:.2%}", colr)

# ---------- 7. optimization ----------
elif page == steps[6]:
    st.subheader("🚀 Model optimization (GridSearchCV)")
    if ss.model is None:
        st.warning("Train a model first.")
    else:
        grids = {
            "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [5, 10, None]},
            "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
            "Decision Tree": {"max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]},
            "KNN": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
        }
        grid = grids[ss.model_name]

        with st.expander("Parameter grid"):
            st.json({k: [str(v) for v in vals] for k, vals in grid.items()})
        folds = st.slider("Cross-validation folds", 2, 10, 3)

        if st.button("Run optimization"):
            X_train, X_test, y_train, y_test = ss.split
            search = GridSearchCV(ss.model, grid, cv=folds, scoring="accuracy", n_jobs=-1)
            with st.spinner("Searching for the best parameters..."):
                search.fit(X_train, y_train)
            ss.best_model = search.best_estimator_
            ss.best_params = search.best_params_
            pred = ss.best_model.predict(X_test)
            ss.opt_scores = {
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0),
            }

        if ss.best_model is not None:
            st.markdown(f'<div class="good"><b>Best parameters:</b> {ss.best_params}</div>',
                        unsafe_allow_html=True)
            compare = pd.DataFrame({"Baseline": ss.base_scores, "Optimized": ss.opt_scores})
            compare = compare.reset_index().melt(id_vars="index", var_name="Model",
                                                 value_name="Score")
            fig = px.bar(compare, x="index", y="Score", color="Model", barmode="group",
                         color_discrete_sequence=[ORANGE, GREEN])
            fig.update_layout(xaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

# ---------- 8. results ----------
elif page == steps[7]:
    st.subheader("🏆 Results summary")
    if ss.model is None:
        st.warning("Train a model first.")
    else:
        # use the optimized model if there is one, otherwise the baseline
        final_model = ss.best_model if ss.best_model is not None else ss.model
        X_train, X_test, y_train, y_test = ss.split
        pred = final_model.predict(X_test)

        scores = {
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
            "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0),
        }

        label = "optimized" if ss.best_model is not None else "baseline"
        st.markdown(f'<div class="good">Showing the <b>{label}</b> {ss.model_name} model. '
                    f'Accuracy: <b>{scores["Accuracy"]:.2%}</b></div>', unsafe_allow_html=True)

        cols = st.columns(4)
        for col, (metric, value), colr in zip(cols, scores.items(), COLORS):
            with col:
                card(metric, f"{value:.2%}", colr)
        st.write("")

        left, right = st.columns(2)
        with left:
            cm = confusion_matrix(y_test, pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual"),
                            title="Confusion matrix")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            if hasattr(final_model, "feature_importances_"):
                imp = pd.DataFrame({"feature": ss.X.columns,
                                    "importance": final_model.feature_importances_})
                imp = imp.sort_values("importance")
                fig = px.bar(imp, x="importance", y="feature", orientation="h",
                             title="Feature importance", color="importance",
                             color_continuous_scale="Viridis")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Feature importance is not available for this model.")

        # build a small text report for download
        report = io.StringIO()
        report.write("ML AutoPilot report\n")
        report.write("===================\n")
        report.write(f"Model: {ss.model_name} ({label})\n")
        report.write(f"Target: {ss.target}\n")
        if ss.best_params:
            report.write(f"Best parameters: {ss.best_params}\n")
        report.write("\n")
        for metric, value in scores.items():
            report.write(f"{metric}: {value:.4f}\n")

        st.download_button("⬇ Download report", report.getvalue(),
                           file_name="ml_report.txt", mime="text/plain")
