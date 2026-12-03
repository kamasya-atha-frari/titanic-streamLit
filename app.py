import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# 1. Konfigurasi Halaman (Wide layout & Judul)
st.set_page_config(
    page_title="Titanic Passenger Insights", page_icon="🚢", layout="wide"
)

# Palet warna konsisten (Navy & Teal)
NAVY = "#1B365D"
TEAL = "#008080"
LIGHT_TEAL = "#4DB6AC"
CORAL = "#E07A5F"


# 2. Load Dataset
@st.cache_data
def load_data():
  url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
  df = pd.read_csv(url)
  return df


raw_df = load_data()

# 3. Data Preparation & Preprocessing (Menjaga raw_df tetap utuh)
clean_df = raw_df.copy()

# A. Handling Missing Values
# Fill missing 'age' with median, 'embarked' with mode
age_median = clean_df["age"].median()
embarked_mode = clean_df["embarked"].mode()[0]

clean_df["age"] = clean_df["age"].fillna(age_median)
clean_df["embarked"] = clean_df["embarked"].fillna(embarked_mode)

# B. Transformed Features
transformed_df = clean_df.copy()

# Min-Max Normalization untuk age dan fare (mempertahankan kolom asli)
transformed_df["age_norm"] = (
    transformed_df["age"] - transformed_df["age"].min()
) / (transformed_df["age"].max() - transformed_df["age"].min())
transformed_df["fare_norm"] = (
    transformed_df["fare"] - transformed_df["fare"].min()
) / (transformed_df["fare"].max() - transformed_df["fare"].min())


# Discretization: age -> age_group
def categorize_age(age):
  if age <= 12:
    return "Child"
  elif age <= 18:
    return "Teen"
  elif age <= 35:
    return "Young Adult"
  elif age <= 60:
    return "Adult"
  else:
    return "Older Adult"


age_order = ["Child", "Teen", "Young Adult", "Adult", "Older Adult"]
transformed_df["age_group"] = transformed_df["age"].apply(categorize_age)
clean_df["age_group"] = transformed_df["age_group"]

# C. Dummy Coding untuk sex dan embarked (tidak untuk survived, tidak dinormalisasi)
dummies = pd.get_dummies(
    transformed_df[["sex", "embarked"]], prefix=["sex", "embarked"], dtype=int
)
transformed_df = pd.concat([transformed_df, dummies], axis=1)

# 4. Sidebar Filters
st.sidebar.header("Filter Passengers")

# Filter 1: Passenger Class
pclass_options = ["All"] + sorted(clean_df["pclass"].unique().tolist())
selected_pclass = st.sidebar.selectbox("Passenger Class", pclass_options)

# Filter 2: Sex
sex_options = ["All"] + sorted(clean_df["sex"].unique().tolist())
selected_sex = st.sidebar.selectbox("Sex", sex_options)

# Filter 3: Age Group
age_group_options = ["All"] + age_order
selected_age_group = st.sidebar.selectbox("Age Group", age_group_options)

# Terapkan Filter ke Dataset
filtered_df = clean_df.copy()
filtered_trans_df = transformed_df.copy()

if selected_pclass != "All":
  filtered_df = filtered_df[filtered_df["pclass"] == selected_pclass]
  filtered_trans_df = filtered_trans_df[
      filtered_trans_df["pclass"] == selected_pclass
  ]

if selected_sex != "All":
  filtered_df = filtered_df[filtered_df["sex"] == selected_sex]
  filtered_trans_df = filtered_trans_df[filtered_trans_df["sex"] == selected_sex]

if selected_age_group != "All":
  filtered_df = filtered_df[filtered_df["age_group"] == selected_age_group]
  filtered_trans_df = filtered_trans_df[
      filtered_trans_df["age_group"] == selected_age_group
  ]

# Header Utama Aplikasi
st.title("Titanic Passenger Insights")
st.markdown("Explore survival patterns across passenger groups")

# 5. Pembagian 4 Tab Utama
tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Explore", "Preprocessing", "Data Explorer"]
)

# ==========================================
# TAB 1: OVERVIEW
# ==========================================
with tab1:
  # KPI Cards
  total_passengers = len(filtered_df)
  survivors = int(filtered_df["survived"].sum()) if total_passengers > 0 else 0
  survival_rate = (
      (survivors / total_passengers * 100) if total_passengers > 0 else 0.0
  )
  avg_fare = filtered_df["fare"].mean() if total_passengers > 0 else 0.0

  kpi1, kpi2, kpi3, kpi4 = st.columns(4)
  kpi1.metric("Passengers in Selection", f"{total_passengers}")
  kpi2.metric("Survivors", f"{survivors}")
  kpi3.metric("Survival Rate", f"{survival_rate:.1f}%")
  kpi4.metric("Average Fare", f"${avg_fare:.2f}")

  st.markdown("---")

  if total_passengers == 0:
    st.warning("No passengers match the selected filter criteria.")
  else:
    col1, col2 = st.columns(2)

    # Chart 1: Survival Counts
    with col1:
      st.subheader("Survival Counts")
      surv_counts = (
          filtered_df["survived"]
          .map({0: "Did Not Survive", 1: "Survived"})
          .value_counts()
      )
      # Pastikan kedua kategori selalu ada
      for cat in ["Did Not Survive", "Survived"]:
        if cat not in surv_counts:
          surv_counts[cat] = 0
      surv_counts = surv_counts[["Did Not Survive", "Survived"]]

      fig1, ax1 = plt.subplots(figsize=(6, 4))
      bars1 = ax1.bar(
          surv_counts.index, surv_counts.values, color=[NAVY, TEAL], width=0.5
      )
      ax1.set_title("Passenger Survival Counts", fontsize=12, fontweight="bold")
      ax1.set_ylabel("Number of Passengers")
      ax1.set_ylim(0, max(surv_counts.values) * 1.15 + 1)
      for bar in bars1:
        yval = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.5,
            int(yval),
            ha="center",
            va="bottom",
            fontsize=10,
        )
      st.pyplot(fig1)

    # Chart 2: Survival Rate by Passenger Class
    with col2:
      st.subheader("Survival Rate by Passenger Class")
      class_surv = filtered_df.groupby("pclass")["survived"].mean() * 100
      fig2, ax2 = plt.subplots(figsize=(6, 4))
      bars2 = ax2.bar(
          class_surv.index.astype(str),
          class_surv.values,
          color=TEAL,
          width=0.5,
      )
      ax2.set_title(
          "Survival Rate (%) by Passenger Class", fontsize=12, fontweight="bold"
      )
      ax2.set_xlabel("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)")
      ax2.set_ylabel("Survival Rate (%)")
      ax2.set_ylim(0, 110)
      for bar in bars2:
        yval = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{yval:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )
      st.pyplot(fig2)

  st.caption(
      "Note: Survival rates and metrics shown above describe this specific"
      " Titanic dataset selection only."
  )

# ==========================================
# TAB 2: EXPLORE
# ==========================================
with tab2:
  st.subheader("Compare Passenger Groups")

  if len(filtered_df) == 0:
    st.warning("No passengers match the selected filter criteria.")
  else:
    # Baris 1: Survival rate by class & Survival rate by sex
    c1, c2 = st.columns(2)

    with c1:
      class_rates = filtered_df.groupby("pclass")["survived"].mean() * 100
      fig_c1, ax_c1 = plt.subplots(figsize=(6, 4))
      bars = ax_c1.bar(
          [f"Class {c}" for c in class_rates.index],
          class_rates.values,
          color=NAVY,
          width=0.5,
      )
      ax_c1.set_title(
          "Survival Rate by Passenger Class", fontsize=11, fontweight="bold"
      )
      ax_c1.set_ylabel("Survival Rate (%)")
      ax_c1.set_ylim(0, 110)
      for bar in bars:
        yval = bar.get_height()
        ax_c1.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{yval:.1f}%",
            ha="center",
            fontsize=9,
        )
      st.pyplot(fig_c1)

    with c2:
      sex_rates = filtered_df.groupby("sex")["survived"].mean() * 100
      colors_sex = [TEAL if s == "female" else NAVY for s in sex_rates.index]
      fig_c2, ax_c2 = plt.subplots(figsize=(6, 4))
      bars = ax_c2.bar(
          sex_rates.index.str.capitalize(),
          sex_rates.values,
          color=colors_sex,
          width=0.45,
      )
      ax_c2.set_title("Survival Rate by Sex", fontsize=11, fontweight="bold")
      ax_c2.set_ylabel("Survival Rate (%)")
      ax_c2.set_ylim(0, 110)
      for bar in bars:
        yval = bar.get_height()
        ax_c2.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 2,
            f"{yval:.1f}%",
            ha="center",
            fontsize=9,
        )
      st.pyplot(fig_c2)

    # Baris 2: Age Distribution (Histogram) & Fare by Class
    c3, c4 = st.columns(2)

    with c3:
      fig_c3, ax_c3 = plt.subplots(figsize=(6, 4))
      ax_c3.hist(
          filtered_df["age"],
          bins=20,
          color=LIGHT_TEAL,
          edgecolor=NAVY,
          alpha=0.85,
      )
      ax_c3.set_title(
          "Age Distribution of Selected Passengers",
          fontsize=11,
          fontweight="bold",
      )
      ax_c3.set_xlabel("Age (Years)")
      ax_c3.set_ylabel("Frequency")
      st.pyplot(fig_c3)

    with c4:
      fare_by_class = filtered_df.groupby("pclass")["fare"].mean()
      fig_c4, ax_c4 = plt.subplots(figsize=(6, 4))
      bars = ax_c4.bar(
          [f"Class {c}" for c in fare_by_class.index],
          fare_by_class.values,
          color=TEAL,
          width=0.5,
      )
      ax_c4.set_title(
          "Average Ticket Fare by Passenger Class",
          fontsize=11,
          fontweight="bold",
      )
      ax_c4.set_ylabel("Average Fare ($)")
      ax_c4.set_ylim(
          0,
          max(fare_by_class.values) * 1.15 + 5
          if len(fare_by_class) > 0
          else 10,
      )
      for bar in bars:
        yval = bar.get_height()
        ax_c4.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 1,
            f"${yval:.1f}",
            ha="center",
            fontsize=9,
        )
      st.pyplot(fig_c4)

  # Descriptive Finding (Asosiasi tanpa klaim kausalitas)
  st.info(
      "**Finding:** In this dataset, higher survival rates are observed among"
      " female passengers and those traveling in 1st class compared to male"
      " passengers and 3rd class travelers."
  )

# ==========================================
# TAB 3: PREPROCESSING
# ==========================================
with tab3:
  st.subheader("Data Inspection & Preparation Methods")

  # Ringkasan Inspeksi Dataset Awal
  with st.expander("0. Dataset Inspection (Shape, Types & .loc Example)"):
    st.write(
        f"**Dataset Shape:** {raw_df.shape[0]} rows and {raw_df.shape[1]}"
        " columns."
    )
    col_info1, col_info2 = st.columns(2)
    with col_info1:
      st.write("**Column Names & Data Types:**")
      dtype_df = pd.DataFrame(
          {"Column": raw_df.columns, "Data Type": raw_df.dtypes.astype(str)}
      )
      st.dataframe(dtype_df, use_container_width=True, hide_index=True)
    with col_info2:
      st.write("**First 5 Rows (Selected via `.loc`):**")
      selected_cols = ["survived", "pclass", "sex", "age", "fare", "embarked"]
      st.dataframe(
          raw_df.loc[0:4, selected_cols], use_container_width=True
      )  # Penggunaan .loc

  # Section 1: Missing Values
  with st.expander("1. Handling Missing Values", expanded=True):
    st.write(
        "Missing `age` values were imputed with the median "
        f"({age_median:.1f}), and missing `embarked` values were filled with"
        f" the most frequent category (`{embarked_mode}`)."
    )
    missing_comp = pd.DataFrame({
        "Column": ["survived", "pclass", "sex", "age", "fare", "embarked"],
        "Missing Before": [
            raw_df[c].isnull().sum()
            for c in ["survived", "pclass", "sex", "age", "fare", "embarked"]
        ],
        "Missing After": [
            clean_df[c].isnull().sum()
            for c in ["survived", "pclass", "sex", "age", "fare", "embarked"]
        ],
    })
    st.dataframe(missing_comp, use_container_width=True, hide_index=True)
    st.caption(
        "Note: The 'deck' column was left out of the analysis due to having too"
        " many missing values."
    )

  # Section 2: Normalization
  with st.expander("2. Min-Max Normalization", expanded=True):
    st.write(
        "Min-Max normalization scales numerical features (`age` and `fare`)"
        " into a [0, 1] range while keeping the original columns intact."
    )
    st.dataframe(
        transformed_df[["age", "age_norm", "fare", "fare_norm"]].head(8),
        use_container_width=True,
    )

  # Section 3: Age Discretization
  with st.expander("3. Age Discretization", expanded=True):
    st.write(
        "Continuous `age` values were grouped into five discrete life-stage"
        " categories: Child (0–12), Teen (13–18), Young Adult (19–35), Adult"
        " (36–60), and Older Adult (61+)."
    )
    st.dataframe(
        transformed_df[["age", "age_group"]].head(8), use_container_width=True
    )

  # Section 4: Dummy Coding
  with st.expander("4. Dummy Coding", expanded=True):
    st.write(
        "Categorical variables (`sex` and `embarked`) were converted into"
        " binary (0/1) dummy variables without encoding `survived` or"
        " normalizing the dummy columns."
    )
    dummy_cols = ["sex", "embarked"] + list(dummies.columns)
    st.dataframe(transformed_df[dummy_cols].head(8), use_container_width=True)

# ==========================================
# TAB 4: DATA EXPLORER
# ==========================================
with tab4:
  st.subheader("Interactive Data Explorer")

  view_choice = st.radio(
      "Select Data View:",
      ["Raw", "Cleaned", "Transformed"],
      horizontal=True,
  )

  if view_choice == "Raw":
    display_df = raw_df.copy()
    default_cols = ["survived", "pclass", "sex", "age", "fare", "embarked"]
  elif view_choice == "Cleaned":
    display_df = filtered_df.copy()
    default_cols = [
        "survived",
        "pclass",
        "sex",
        "age",
        "age_group",
        "fare",
        "embarked",
    ]
  else:
    display_df = filtered_trans_df.copy()
    default_cols = [
        "survived",
        "pclass",
        "age",
        "age_norm",
        "fare",
        "fare_norm",
        "age_group",
    ] + list(dummies.columns)

  chosen_cols = st.multiselect(
      "Choose columns to display:",
      options=display_df.columns.tolist(),
      default=[c for c in default_cols if c in display_df.columns],
  )

  st.write(f"**Showing {len(display_df)} rows** based on current selection:")

  if chosen_cols:
    st.dataframe(display_df[chosen_cols], use_container_width=True, height=400)
  else:
    st.warning("Please select at least one column to display.")
