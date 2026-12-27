"""Login / signup UI backed by MongoDB (see storage.py)."""
import streamlit as st

import storage


def auth_gate() -> str:
    """Return the logged-in username, or render login/signup and stop."""
    if st.session_state.get("user"):
        return st.session_state["user"]

    st.title("Financial Portfolio Intelligence")
    st.caption("Sign in or create an account to continue.")

    try:
        storage.ping()
    except Exception as e:
        st.error(f"Cannot reach MongoDB: {e}")
        st.info(
            "Set `MONGODB_URI` in Streamlit secrets (cloud) or `.streamlit/secrets.toml` (local)."
        )
        st.stop()

    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])

    with tab_login:
        with st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                if storage.verify_user(u, p):
                    st.session_state["user"] = u
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

    with tab_signup:
        with st.form("signup_form"):
            u = st.text_input("Username", key="su_user")
            p = st.text_input("Password", type="password", key="su_pw")
            p2 = st.text_input("Confirm password", type="password", key="su_pw2")
            if st.form_submit_button("Create account"):
                if p != p2:
                    st.error("Passwords do not match.")
                else:
                    ok, msg = storage.create_user(u, p)
                    (st.success if ok else st.error)(msg)

    st.stop()