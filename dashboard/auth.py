"""Login for the single-user dashboard.

Create or change the account with: python -m dashboard.auth
"""
import getpass, hashlib, hmac, json, os, secrets, time
from pathlib import Path

CREDENTIALS = Path(__file__).resolve().parents[1] / '.auth' / 'credentials.json'
MIN_LENGTH = 10
MAX_FAILURES, LOCK_SECONDS = 5, 60
PRIVACY = ('**Privacy notice.** This research application uses only MNIST images of handwritten digits. '
           'It does not collect personal information about its user or anyone else. The username and a salted hash '
           'of the password are stored only on this computer. You do not need to use your real name as username.')
failures = []


def hash_password(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1).hex()


def save_credentials(username, password):
    username = username.strip()
    if not username:
        raise ValueError('The username is empty.')
    if len(password) < MIN_LENGTH:
        raise ValueError(f'The password needs at least {MIN_LENGTH} characters.')
    salt = secrets.token_bytes(16)
    CREDENTIALS.parent.mkdir(parents=True, exist_ok=True)
    temporary = CREDENTIALS.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(username=username, salt=salt.hex(), hash=hash_password(password, salt))), encoding='utf-8')
    temporary.replace(CREDENTIALS)


def load_credentials():
    """Return the stored account, or None if it is missing or damaged. Access is then refused."""
    try:
        record = json.loads(CREDENTIALS.read_text(encoding='utf-8'))
        bytes.fromhex(record['salt'])
        return record if record['username'] and record['hash'] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def verify(username, password):
    record = load_credentials()
    if record is None:
        return False
    # Always compute the hash, so that a wrong username takes as long as a wrong password.
    password_ok = hmac.compare_digest(hash_password(password, bytes.fromhex(record['salt'])), record['hash'])
    username_ok = hmac.compare_digest(username.strip().encode(), record['username'].encode())
    return password_ok and username_ok


def lock_remaining(now):
    """Seconds until another attempt is allowed. The limit applies to all browser sessions together."""
    failures[:] = [t for t in failures if now - t < LOCK_SECONDS]
    return LOCK_SECONDS - (now - failures[-MAX_FAILURES]) if len(failures) >= MAX_FAILURES else 0


def require_login(st):
    """Stop the page here unless this browser session is signed in."""
    record = load_credentials()
    if record is None:
        st.title('HierFAVG — Sign in')
        st.error('No valid account found. Run `python -m dashboard.auth` in the project folder, then reload this page.')
        st.stop()
    # The session refers to the stored hash, so changing the password signs out every session.
    if st.session_state.get('signed_in') == record['hash']:
        st.sidebar.caption(f"Signed in as {record['username']}")
        if st.sidebar.button('Log out', key='logout'):
            st.session_state.clear()
            st.rerun()
        with st.sidebar.expander('Privacy'):
            st.markdown(PRIVACY)
        return
    st.title('HierFAVG — Sign in')
    with st.form('login'):
        username = st.text_input('Username', key='login_username')
        password = st.text_input('Password', type='password', key='login_password')
        submitted = st.form_submit_button('Sign in')
    if submitted:
        wait = lock_remaining(time.monotonic())
        if wait > 0:
            st.error(f'Too many failed attempts. Try again in {int(wait) + 1} seconds.')
        elif verify(username, password):
            failures.clear()
            st.session_state.clear()
            st.session_state['signed_in'] = record['hash']
            st.rerun()
        else:
            failures.append(time.monotonic())
            st.error('Wrong username or password.')
    st.info(PRIVACY)
    st.stop()


def main():
    username = input('Username: ')
    password = getpass.getpass(f'Password (at least {MIN_LENGTH} characters, not shown): ')
    if password != getpass.getpass('Repeat password: '):
        raise SystemExit('The passwords do not match. Nothing was saved.')
    try:
        save_credentials(username, password)
    except ValueError as exc:
        raise SystemExit(f'{exc} Nothing was saved.')
    print('Account saved in', os.path.relpath(CREDENTIALS))


if __name__ == '__main__':
    main()
