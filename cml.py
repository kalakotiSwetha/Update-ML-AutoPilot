import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="ML AutoPilot", page_icon="🤖", layout="wide")

# ---------- ML AUTOPILOT: PREMIUM DARK + FUTURISTIC THEME ----------
PRIMARY_ACCENT = "#9B8CFF"
SECONDARY_ACCENT = "#5DE2E7"

CARD_BACKGROUND = "#202438"
PANEL_BACKGROUND = "#292E45"

PRIMARY_TEXT = "#FFFFFF"
SECONDARY_TEXT = "#B8BCD0"

SUCCESS_BACKGROUND = "#17363C"
SUCCESS_TEXT = "#5DE2E7"

# Reusable chart palette
TEAL = SECONDARY_ACCENT
BLUE = PRIMARY_ACCENT
AMBER = "#F2C66D"
VIOLET = "#B7A9FF"
ROSE = "#E58B9A"
COLORS = [PRIMARY_ACCENT, SECONDARY_ACCENT, AMBER, VIOLET, ROSE]


# ---------- small helpers ----------
def style_fig(fig):
    """Apply the ML AutoPilot premium dark chart styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PRIMARY_TEXT, family="sans-serif"),
        title_font=dict(color=PRIMARY_TEXT),
        legend=dict(font=dict(color=SECONDARY_TEXT)),
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(
            title_font=dict(color=SECONDARY_TEXT),
            tickfont=dict(color=SECONDARY_TEXT),
            gridcolor="#34394F",
            zerolinecolor="#454B63",
        ),
        yaxis=dict(
            title_font=dict(color=SECONDARY_TEXT),
            tickfont=dict(color=SECONDARY_TEXT),
            gridcolor="#34394F",
            zerolinecolor="#454B63",
        ),
    )
    return fig


def status_for(score):
    """Emoji + word for a score, like the Growing / Stable tags in the mockup."""
    if score >= 0.90:
        return "🟢 Excellent"
    if score >= 0.75:
        return "🟡 Good"
    return "🔴 Needs work"


def score_dict(y_true, pred):
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_true, pred, average="weighted", zero_division=0),
    }


def show_metrics(items):
    """Row of st.metric boxes inside bordered containers."""
    cols = st.columns(len(items))
    for col, (label, value) in zip(cols, items):
        with col:
            with st.container(border=True):
                st.metric(label, value)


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
            "opt_scores": None, "best_params": None, "best_model": None,
            "compare": None, "trained": None}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value
ss = st.session_state

# ---------- sidebar workflow ----------
st.sidebar.title("◈ ML AutoPilot")
st.sidebar.caption("Automate • Explore • Predict")
page = st.sidebar.radio("Workflow", steps)

done = [ss.df is not None, ss.df is not None, ss.clean is not None, ss.X is not None,
        ss.split is not None, ss.model is not None, ss.best_model is not None,
        ss.best_model is not None]
st.sidebar.divider()
st.sidebar.progress(sum(done) / len(done), text=f"{sum(done)} of {len(done)} steps done")
for name, ok in zip(steps, done):
    st.sidebar.write(("✅ " if ok else "⬜ ") + name)
st.sidebar.info("💡 Smart tip: use cross-validation for more reliable results!")

# ---------- header + KPI row ----------
st.title("ML AutoPilot  ◈")
st.caption("MODEL INTELLIGENCE  /  DATA EXPLORATION  /  AUTOMATED TRAINING")

current = ss.clean if ss.clean is not None else ss.df
rows = f"{current.shape[0]:,}" if current is not None else "0"
cols_n = current.shape[1] if current is not None else 0
missing_n = int(current.isna().sum().sum()) if current is not None else 0
if ss.opt_scores and ss.best_model is not None:
    best_acc = f"{ss.opt_scores['Accuracy']:.1%}"
elif ss.base_scores and ss.model is not None:
    best_acc = f"{ss.base_scores['Accuracy']:.1%}"
else:
    best_acc = "—"

show_metrics([("ROWS", rows), ("COLUMNS", cols_n),
              ("MISSING CELLS", missing_n), ("MODEL ACCURACY", best_acc)])
st.divider()

# ---------- 1. upload ----------
if page == steps[0]:
    with st.container(border=True):
        st.subheader("📂 Upload your dataset")
        file = st.file_uploader("Choose a CSV file", type="csv")
        if file is not None:
            ss.df = pd.read_csv(file)
            ss.clean = None
        if st.button("Use sample credit data instead"):
            ss.df = make_sample_data()
            ss.clean = None
            st.rerun()

        if ss.df is not None:
            st.success("✔ Dataset loaded successfully!")
            st.dataframe(ss.df.head(), width="stretch")

# every page after upload needs data
elif ss.df is None:
    st.warning("Please upload a dataset first (step 1).")

# ---------- 2. overview + EDA ----------
elif page == steps[1]:
    df = ss.df
    with st.container(border=True):
        st.subheader("📊 Data overview")
        tab1, tab2, tab3 = st.tabs(["Preview", "Statistics", "Missing values"])
        with tab1:
            st.dataframe(df.head(20), width="stretch")
        with tab2:
            st.dataframe(df.describe(include="all").T, width="stretch")
        with tab3:
            missing = df.isna().sum().reset_index()
            missing.columns = ["column", "missing"]
            fig = px.bar(missing, x="column", y="missing", color="missing",
                         color_continuous_scale=[BLUE, AMBER])
            st.plotly_chart(style_fig(fig), width="stretch")

    with st.container(border=True):
        st.subheader("🔍 Exploratory data analysis")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(exclude="number").columns.tolist()

        e1, e2, e3 = st.tabs(["Histogram", "Scatter", "Category counts"])
        with e1:
            if num_cols:
                col = st.selectbox("Column", num_cols, key="hist_col")
                fig = px.histogram(df, x=col, nbins=30, color_discrete_sequence=[TEAL])
                st.plotly_chart(style_fig(fig), width="stretch")
            else:
                st.info("No numeric columns.")
        with e2:
            if len(num_cols) >= 2:
                x = st.selectbox("X axis", num_cols, key="sc_x")
                y = st.selectbox("Y axis", num_cols, index=1, key="sc_y")
                colour = st.selectbox("Colour by", [None] + cat_cols, key="sc_c")
                fig = px.scatter(df, x=x, y=y, color=colour, color_discrete_sequence=COLORS)
                st.plotly_chart(style_fig(fig), width="stretch")
            else:
                st.info("Need at least two numeric columns.")
        with e3:
            if cat_cols:
                col = st.selectbox("Column", cat_cols, key="cat_col")
                counts = df[col].value_counts().reset_index()
                counts.columns = [col, "count"]
                fig = px.pie(counts, names=col, values="count", hole=0.55,
                             color_discrete_sequence=COLORS)
                st.plotly_chart(style_fig(fig), width="stretch")
            else:
                st.info("No text columns.")

# ---------- 3. cleaning ----------
elif page == steps[2]:
    with st.container(border=True):
        st.subheader("🧹 Data cleaning")
        df = ss.df.copy()

        drop_cols = st.multiselect("Columns to drop", df.columns)
        left, right = st.columns(2)
        with left:
            num_fill = st.selectbox("Fill missing numbers with",
                                    ["mean", "median", "zero", "drop rows"])
        with right:
            cat_fill = st.selectbox("Fill missing text with",
                                    ["most frequent", "Unknown", "drop rows"])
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
            st.dataframe(ss.clean.head(), width="stretch")

# ---------- 4. preprocessing ----------
elif page == steps[3]:
    with st.container(border=True):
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
                st.dataframe(X.head(), width="stretch")

# ---------- 5. split ----------
elif page == steps[4]:
    with st.container(border=True):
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
                ss.compare = ss.trained = None
            if ss.split is not None:
                show_metrics([("Training rows", len(ss.split[0])),
                              ("Test rows", len(ss.split[1]))])

# ---------- 6. model selection ----------
elif page == steps[5]:
    with st.container(border=True):
        st.subheader("🧠 Model selection")
        if ss.split is None:
            st.warning("Split the data first.")
        else:
            X_train, X_test, y_train, y_test = ss.split
            metric_names = ["Accuracy", "Precision", "Recall", "F1 Score"]

            # ----- step 1: compare all the models -----
            st.markdown("#### Step 1: compare the models")
            rank_by = st.selectbox("Pick the best model using", metric_names)

            if st.button("📊 Compare all models", type="primary"):
                candidates = {
                    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
                    "Logistic Regression": LogisticRegression(max_iter=1000),
                    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
                    "KNN": KNeighborsClassifier(n_neighbors=5),
                }
                results = []
                trained = {}
                bar = st.progress(0.0, text="Starting...")
                for i, (name, model) in enumerate(candidates.items()):
                    bar.progress(i / len(candidates), text=f"Training {name}...")
                    model.fit(X_train, y_train)
                    row = score_dict(y_test, model.predict(X_test))
                    # cross-validation on the training data gives a steadier number
                    row["CV Accuracy"] = cross_val_score(model, X_train, y_train,
                                                         cv=3, scoring="accuracy").mean()
                    row["Model"] = name
                    results.append(row)
                    trained[name] = model
                bar.empty()
                ss.compare = pd.DataFrame(results)
                ss.trained = trained
                ss.model = ss.best_model = None
                st.rerun()

            if ss.compare is not None:
                table = ss.compare.sort_values(rank_by, ascending=False).reset_index(drop=True)
                best_name = table.loc[0, "Model"]
                st.success(f"🏆 Best model by {rank_by}: {best_name} "
                           f"({table.loc[0, rank_by]:.2%})")

                # show the scores as percentages, best model on top
                show = table[["Model"] + metric_names + ["CV Accuracy"]].copy()
                for c in metric_names + ["CV Accuracy"]:
                    show[c] = show[c] * 100
                show.insert(0, "Rank", range(1, len(show) + 1))
                config = {c: st.column_config.NumberColumn(c, format="%.2f%%")
                          for c in metric_names + ["CV Accuracy"]}
                config[rank_by] = st.column_config.ProgressColumn(
                    rank_by, min_value=0, max_value=100, format="%.2f%%")
                st.dataframe(show, hide_index=True, width="stretch",
                             column_config=config)

                chart_data = table.melt(id_vars="Model", value_vars=metric_names,
                                        var_name="Metric", value_name="Score")
                fig = px.bar(chart_data, x="Model", y="Score", color="Metric",
                             barmode="group", color_discrete_sequence=COLORS)
                fig.update_layout(xaxis_title="")
                st.plotly_chart(style_fig(fig), width="stretch")

                # ----- step 2: select the model to carry forward -----
                st.markdown("#### Step 2: select the model")
                names = table["Model"].tolist()
                choice = st.selectbox(
                    "Model to use",
                    names,
                    format_func=lambda n: f"🏆 {n} (best)" if n == best_name else n,
                )

                if st.button("✅ Use this model"):
                    ss.model = ss.trained[choice]
                    ss.model_name = choice
                    ss.best_model = None
                    chosen = ss.compare[ss.compare["Model"] == choice].iloc[0]
                    ss.base_scores = {m: float(chosen[m]) for m in metric_names}
                    st.rerun()

                if ss.model is not None:
                    st.success(f"Selected model: {ss.model_name}")
                    show_metrics([(m, f"{v:.2%}") for m, v in ss.base_scores.items()])

# ---------- 7. optimization ----------
elif page == steps[6]:
    with st.container(border=True):
        st.subheader("🚀 Model optimization (GridSearchCV)")
        if ss.model is None:
            st.warning("Train a model first.")
        else:
            grids = {
                "Random Forest": {"n_estimators": [50, 100, 200], "max_depth": [5, 10, None]},
                "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
                "Decision Tree": {"max_depth": [3, 5, 10, None],
                                  "min_samples_split": [2, 5, 10]},
                "KNN": {"n_neighbors": [3, 5, 7, 11], "weights": ["uniform", "distance"]},
            }
            grid = grids[ss.model_name]

            with st.expander("Parameter grid"):
                st.json({k: [str(v) for v in vals] for k, vals in grid.items()})
            folds = st.slider("Cross-validation folds", 2, 10, 3)

            if st.button("Run optimization", type="primary"):
                X_train, X_test, y_train, y_test = ss.split
                search = GridSearchCV(ss.model, grid, cv=folds, scoring="accuracy", n_jobs=-1)
                with st.spinner("Searching for the best parameters..."):
                    search.fit(X_train, y_train)
                ss.best_model = search.best_estimator_
                ss.best_params = search.best_params_
                ss.opt_scores = score_dict(y_test, ss.best_model.predict(X_test))
                st.rerun()

            if ss.best_model is not None:
                st.success(f"Best parameters: {ss.best_params}")
                compare = pd.DataFrame({"Baseline": ss.base_scores, "Optimized": ss.opt_scores})
                compare = compare.reset_index().melt(id_vars="index", var_name="Model",
                                                     value_name="Score")
                fig = px.bar(compare, x="index", y="Score", color="Model", barmode="group",
                             color_discrete_sequence=[AMBER, TEAL])
                fig.update_layout(xaxis_title="")
                st.plotly_chart(style_fig(fig), width="stretch")

# ---------- 8. results ----------
elif page == steps[7]:
    if ss.model is None:
        st.warning("Train a model first.")
    else:
        # use the optimized model if there is one, otherwise the baseline
        final_model = ss.best_model if ss.best_model is not None else ss.model
        X_train, X_test, y_train, y_test = ss.split
        pred = final_model.predict(X_test)
        scores = score_dict(y_test, pred)
        label = "optimized" if ss.best_model is not None else "baseline"

        st.success(f"Showing the {label} {ss.model_name} model. "
                   f"Accuracy: {scores['Accuracy']:.2%}")
        show_metrics([(m, f"{v:.2%}") for m, v in scores.items()])

        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                cm = confusion_matrix(y_test, pred)
                fig = px.imshow(cm, text_auto=True, color_continuous_scale=[[0, CARD_BACKGROUND], [0.5, PRIMARY_ACCENT], [1, SECONDARY_ACCENT]],
                                labels=dict(x="Predicted", y="Actual"),
                                title="Confusion matrix")
                st.plotly_chart(style_fig(fig), width="stretch")
        with right:
            with st.container(border=True):
                if hasattr(final_model, "feature_importances_"):
                    imp = pd.DataFrame({"feature": ss.X.columns,
                                        "importance": final_model.feature_importances_})
                    imp = imp.sort_values("importance")
                    fig = px.bar(imp, x="importance", y="feature", orientation="h",
                                 title="Feature importance", color="importance",
                                 color_continuous_scale=[BLUE, TEAL])
                    st.plotly_chart(style_fig(fig), width="stretch")
                else:
                    st.info("Feature importance is not available for this model.")

        # table like the "Content Performance" panel
        with st.container(border=True):
            st.subheader("📋 Model performance")
            # scores are shown as percentages (0-100)
            table = pd.DataFrame({
                "Metric": list(scores.keys()),
                "Final score": [v * 100 for v in scores.values()],
                "Baseline": [(ss.base_scores.get(m, v) if ss.base_scores else v) * 100
                             for m, v in scores.items()],
                "Status": [status_for(v) for v in scores.values()],
            })
            table["Change"] = table["Final score"] - table["Baseline"]
            st.dataframe(
                table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Final score": st.column_config.ProgressColumn(
                        "Final score", min_value=0, max_value=100, format="%.2f%%"),
                    "Baseline": st.column_config.NumberColumn("Baseline", format="%.2f%%"),
                    "Change": st.column_config.NumberColumn("Change", format="%+.2f%%"),
                },
            )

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
                           file_name="ml_report.txt", mime="text/plain", type="primary")