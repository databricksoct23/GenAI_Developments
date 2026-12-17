
import json
import streamlit as st
import firebase_admin

from firebase_admin import credentials, firestore


@st.cache_resource
def initialize_firebase():

    service_account_info = json.loads(
        st.secrets["FIREBASE_SERVICE_ACCOUNT"]
    )

    try:
        app = firebase_admin.get_app()

    except ValueError:
        cred = credentials.Certificate(service_account_info)

        app = firebase_admin.initialize_app(
            cred,
            {"project_id": "vaasou-725b0"}
        )

    # Connect to your actual Firestore database
    db = firestore.client(
        app=app,
        database_id="vaas135"
    )

    return db


db = initialize_firebase()
