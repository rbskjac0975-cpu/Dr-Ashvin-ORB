"""Google account authentication gate for the whole dashboard.

Uses Streamlit's built-in OpenID Connect authentication (st.login/st.user).
Password-based access and open/dev access are intentionally not supported.
"""
from __future__ import annotations

import hashlib
import os
from typing import Optional

import streamlit as st
import store

# Compatibility helpers for legacy tests; password helpers are not an access mechanism.
_SALT = "orb-command-center::"
_META_KEY = "auth_pw_hash"


def hash_password(pw: str) -> str:
    return hashlib.sha256((_SALT + pw).encode("utf-8")).hexdigest()


def _secret(key: str) -> Optional[str]:
    try:
        value = st.secrets.get(key)
        return str(value) if value else None
    except Exception:
        return None


def host_hash() -> Optional[str]:
    h = os.environ.get("APP_PASSWORD_HASH") or _secret("APP_PASSWORD_HASH")
    if h:
        return h.strip().lower()
    pw = os.environ.get("APP_PASSWORD") or _secret("APP_PASSWORD")
    return hash_password(pw) if pw else None


def host_locked() -> bool:
    return host_hash() is not None


def stored_hash() -> Optional[str]:
    return store.get_meta(_META_KEY)


def configured_hash() -> Optional[str]:
    return host_hash() or stored_hash()


def is_set() -> bool:
    return configured_hash() is not None


def set_password(pw: str) -> None:
    if host_locked():
        raise RuntimeError("Password is set by the host.")
    store.set_meta(_META_KEY, hash_password(pw))


def change_password(old_pw: str, new_pw: str) -> bool:
    if host_locked():
        raise RuntimeError("Password is set by the host.")
    if hash_password(old_pw) != configured_hash():
        return False
    store.set_meta(_META_KEY, hash_password(new_pw))
    return True


def remove_password() -> None:
    store.delete_meta(_META_KEY)


def _identity_email() -> str:
    try:
        user = st.user
    except Exception:
        return ""
    if user is None:
        return ""
    try:
        email = user.get("email")
    except Exception:
        email = getattr(user, "email", None)
    return str(email or "").strip().lower()


def _google_identity_allowed() -> bool:
    email = _identity_email()

    allowed = os.environ.get("GOOGLE_ALLOWED_EMAILS") or _secret("GOOGLE_ALLOWED_EMAILS")
    if allowed:
        allowed_emails = {
            item.strip().lower()
            for item in str(allowed).replace(";", ",").split(",")
            if item.strip()
        }
        return bool(email and email in allowed_emails)

    allowed_domain = os.environ.get("GOOGLE_ALLOWED_DOMAIN") or _secret("GOOGLE_ALLOWED_DOMAIN")
    if allowed_domain:
        domain = str(allowed_domain).strip().lower().lstrip("@")
        return bool(email and email.endswith("@" + domain))

    return True


def logged_in() -> bool:
    """Return True only for an authenticated Google identity."""
    try:
        user = st.user
        if bool(getattr(user, "is_logged_in", False)):
            return _google_identity_allowed()
    except Exception:
        pass
    return bool(st.session_state.get("_google_authed")) and _google_identity_allowed()


def _shell(body) -> None:
    st.markdown(
        "<div style='max-width:360px;margin:10vh auto 0 auto;text-align:center'>"
        "<div style='font-size:34px'>🔐</div>"
        "<h3 style='margin:6px 0 18px 0'>ORB Command Center</h3></div>",
        unsafe_allow_html=True,
    )
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        body()
    st.stop()


def _login_screen() -> None:
    def body():
        st.caption("Sign in with your Google account to continue.")
        if st.button("Continue with Google", type="primary", use_container_width=True):
            st.login("google")

    _shell(body)


def require_login() -> None:
    """Require Google authentication before the dashboard renders."""
    if logged_in():
        return
    _login_screen()


def sidebar_controls() -> None:
    """Show the authenticated Google account and sign-out control."""
    email = _identity_email()
    if email:
        st.caption(f"Signed in: {email}")
    if st.button("Sign out", key="_google_logout", use_container_width=True):
        st.session_state._google_authed = False
        st.logout()
