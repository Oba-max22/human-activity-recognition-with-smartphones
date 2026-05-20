
import streamlit as st
import pandas as pd
import numpy as np
from keras.models import load_model

st.set_page_config(page_title="Human Activity Recognition", layout="wide")

@st.cache_resource
def load_har_model():
    return load_model("har_ffn.keras")

model = load_har_model()

CLASS_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

st.title("Human Activity Recognition")
st.write("Upload a CSV from the UCI HAR dataset (typically 561 features per row).")

uploaded = st.file_uploader(
    "Upload feature CSV",
    type=["csv"]
)

if uploaded:
    try:
        df = pd.read_csv(uploaded)

        st.subheader("Preview")
        st.dataframe(df.head())

        X = df.values

        preds = model.predict(X)

        if preds.shape[1] == len(CLASS_NAMES):
            labels = np.argmax(preds, axis=1)
            results = [CLASS_NAMES[i] for i in labels]

            out = df.copy()
            out["Predicted_Activity"] = results

            st.subheader("Predictions")
            st.dataframe(out[["Predicted_Activity"]])

            csv = out.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download predictions",
                csv,
                "predictions.csv",
                "text/csv"
            )
        else:
            st.error(
                f"Model output shape {preds.shape} does not match expected classes."
            )

    except Exception as e:
        st.error(f"Error: {e}")

st.markdown("---")
st.write("Deploy on Streamlit Cloud by uploading this app together with har_ffn.keras")
