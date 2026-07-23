import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Banking Fraud Detection Dashboard")

# --------------------------------------------------
# LOAD MODEL AND SCALER
# --------------------------------------------------

model_path = "models/fraud_detection_model.pkl"
scaler_path = "models/scaler.pkl"

if not os.path.exists(model_path):
    st.error("❌ Model file not found: models/fraud_detection_model.pkl")
    st.stop()

if not os.path.exists(scaler_path):
    st.error("❌ Scaler file not found: models/scaler.pkl")
    st.stop()

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

st.sidebar.header("📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload creditcard.csv",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.sidebar.success("✅ Dataset uploaded successfully")

    # --------------------------------------------------
    # DATASET STATISTICS
    # --------------------------------------------------

    st.header("📊 Transaction Overview")

    total_transactions = len(df)

    if "Class" in df.columns:

        legitimate_transactions = (df["Class"] == 0).sum()
        fraudulent_transactions = (df["Class"] == 1).sum()

        fraud_percentage = (
            fraudulent_transactions / total_transactions
        ) * 100

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Transactions",
                f"{total_transactions:,}"
            )

        with col2:
            st.metric(
                "Legitimate Transactions",
                f"{legitimate_transactions:,}"
            )

        with col3:
            st.metric(
                "Fraudulent Transactions",
                f"{fraudulent_transactions:,}"
            )

        with col4:
            st.metric(
                "Fraud Percentage",
                f"{fraud_percentage:.2f}%"
            )

    else:

        st.warning(
            "⚠️ Class column is not available in the uploaded dataset."
        )

    # --------------------------------------------------
    # TRANSACTION AMOUNT ANALYSIS
    # --------------------------------------------------

    st.header("💰 Transaction Amount Analysis")

    if "Amount" in df.columns:

        st.write("Transaction Amount Statistics")

        st.dataframe(
            df["Amount"].describe()
        )

        fig, ax = plt.subplots()

        ax.hist(
            df["Amount"],
            bins=50
        )

        ax.set_title("Transaction Amount Distribution")
        ax.set_xlabel("Transaction Amount")
        ax.set_ylabel("Number of Transactions")

        st.pyplot(fig)

    # --------------------------------------------------
    # FRAUD VS LEGITIMATE CHART
    # --------------------------------------------------

    st.header("📈 Fraud vs Legitimate Transactions")

    if "Class" in df.columns:

        class_counts = df["Class"].value_counts()

        labels = [
            "Legitimate",
            "Fraudulent"
        ]

        values = [
            class_counts.get(0, 0),
            class_counts.get(1, 0)
        ]

        fig, ax = plt.subplots()

        ax.bar(
            labels,
            values
        )

        ax.set_title(
            "Fraud vs Legitimate Transactions"
        )

        ax.set_ylabel(
            "Number of Transactions"
        )

        st.pyplot(fig)

    # --------------------------------------------------
    # MODEL PERFORMANCE
    # --------------------------------------------------

    st.header("🤖 Model Performance")

    st.write(
        "The trained Machine Learning model is used "
        "to predict whether a transaction is legitimate "
        "or fraudulent."
    )

    st.success(
        "✅ Trained fraud detection model loaded successfully."
    )

    # --------------------------------------------------
    # INDIVIDUAL TRANSACTION PREDICTION
    # --------------------------------------------------

    st.header("🔍 Individual Transaction Prediction")

    st.write(
        "Select one transaction from the uploaded dataset "
        "to check whether it is legitimate or fraudulent."
    )

    transaction_index = st.number_input(
        "Enter Transaction Row Number",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        step=1
    )

    if st.button("🔮 Predict Transaction"):

        # Select one transaction
        transaction_data = df.iloc[
            [transaction_index]
        ].copy()

        # Save actual Class value if available
        actual_class = None

        if "Class" in transaction_data.columns:

            actual_class = transaction_data[
                "Class"
            ].iloc[0]

            # Remove Class before prediction
            transaction_data = transaction_data.drop(
                "Class",
                axis=1
            )

        # Scale transaction data
        transaction_scaled = scaler.transform(
            transaction_data
        )

        # Make prediction
        prediction = model.predict(
            transaction_scaled
        )

        # Get fraud probability
        probability = model.predict_proba(
            transaction_scaled
        )[:, 1]

        # --------------------------------------------------
        # DISPLAY RESULT
        # --------------------------------------------------

        st.subheader(
            "Prediction Result"
        )

        if prediction[0] == 1:

            st.error(
                "🚨 Fraudulent Transaction Detected"
            )

        else:

            st.success(
                "✅ Legitimate Transaction"
            )

        st.metric(
            "Fraud Probability",
            f"{probability[0] * 100:.2f}%"
        )

        # --------------------------------------------------
        # SHOW ACTUAL CLASS
        # --------------------------------------------------

        if actual_class is not None:

            st.write(
                f"Actual Class: {actual_class}"
            )

            if actual_class == 1:

                st.write(
                    "Actual Result: 🚨 Fraudulent"
                )

            else:

                st.write(
                    "Actual Result: ✅ Legitimate"
                )

else:

    st.info(
        "👈 Please upload the creditcard.csv file "
        "from the sidebar to start."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.write(
    "💳 Credit Card Fraud Detection using Machine Learning"
)