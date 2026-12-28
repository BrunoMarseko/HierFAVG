from pathlib import Path
import pytest
from dashboard import auth

APP = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'
USER, PASSWORD = 'researcher', 'correct horse battery'


@pytest.fixture(autouse=True)
def account(tmp_path, monkeypatch):
    """Use a temporary account, never the real one."""
    monkeypatch.setattr(auth, 'CREDENTIALS', tmp_path / 'auth' / 'credentials.json')
    auth.failures.clear()
    auth.save_credentials(USER, PASSWORD)
    yield
    auth.failures.clear()


def test_valid_credentials():
    assert auth.verify(USER, PASSWORD)


@pytest.mark.parametrize('username,password', [(USER, 'wrong password'), ('someone', PASSWORD), (USER, ''), ('', PASSWORD), ('', ''), (USER, PASSWORD.upper())])
def test_invalid_credentials(username, password):
    assert not auth.verify(username, password)


def test_password_is_salted_and_not_stored():
    first = auth.CREDENTIALS.read_text()
    auth.save_credentials(USER, PASSWORD)
    assert PASSWORD not in first and auth.CREDENTIALS.read_text() != first
    assert auth.verify(USER, PASSWORD)


@pytest.mark.parametrize('username,password', [('', PASSWORD), ('  ', PASSWORD), (USER, 'short')])
def test_weak_account_is_refused(username, password):
    with pytest.raises(ValueError): auth.save_credentials(username, password)
    assert auth.verify(USER, PASSWORD)


@pytest.mark.parametrize('content', [None, '', '{}', '[]', '{"username":"researcher","salt":"zz","hash":"x"}'])
def test_missing_or_damaged_account_refuses_access(content):
    auth.CREDENTIALS.unlink()
    if content is not None: auth.CREDENTIALS.write_text(content)
    assert auth.load_credentials() is None and not auth.verify(USER, PASSWORD)


def test_lock_after_repeated_failures():
    auth.failures.extend([100.] * (auth.MAX_FAILURES - 1))
    assert auth.lock_remaining(101) == 0
    auth.failures.append(101.)
    assert auth.lock_remaining(102) > 0
    assert auth.lock_remaining(102 + auth.LOCK_SECONDS) == 0


# The tests below run the real dashboard page without a browser.

@pytest.fixture
def page():
    testing = pytest.importorskip('streamlit.testing.v1')
    return testing.AppTest.from_file(str(APP), default_timeout=60).run()


def sign_in(page, username, password):
    page.text_input(key='login_username').input(username)
    page.text_input(key='login_password').input(password)
    return page.button[0].click().run()


def is_protected(page):
    """Only the login form is shown: no launch form, results or tabs."""
    return not page.exception and page.title[0].value.endswith('Sign in') and not page.selectbox and not page.tabs and not page.dataframe


def test_page_is_protected_without_login(page):
    assert is_protected(page)


def test_page_stays_protected_after_wrong_password(page):
    sign_in(page, USER, 'wrong password')
    assert is_protected(page) and page.error


def test_page_is_protected_without_account(page):
    auth.CREDENTIALS.unlink()
    page.run()
    assert is_protected(page) and not page.text_input


def test_page_login_and_logout(page):
    sign_in(page, USER, PASSWORD)
    assert not page.exception and page.selectbox and page.tabs
    page.button(key='logout').click().run()
    assert is_protected(page)


def test_password_change_signs_out(page):
    sign_in(page, USER, PASSWORD)
    assert page.tabs
    auth.save_credentials(USER, PASSWORD + ' new')
    page.run()
    assert is_protected(page)


def test_page_locks_after_repeated_failures(page):
    for _ in range(auth.MAX_FAILURES): sign_in(page, USER, 'wrong password')
    sign_in(page, USER, PASSWORD)
    assert is_protected(page) and 'Too many' in page.error[0].value
