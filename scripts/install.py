"""Interactive project setup: data, cleaning, checks and notebooks.

Started by setup.bat / setup.ps1 (Windows) or setup.sh (macOS, Linux), which
install uv and the packages first. Safe to run again: finished steps are skipped.

    uv run python scripts/install.py          # asks before each step
    uv run python scripts/install.py --yes    # takes the default answer everywhere
"""

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
COMPETITION = "whats-cooking"
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"
TOKEN_URL = "https://www.kaggle.com/settings"  # API section

ASSUME_DEFAULTS = False

# Ways the Kaggle tool (this version and older ones) says it isn't signed in.
NOT_SIGNED_IN = (
    "authentication required",
    "you must authenticate",
    "could not find kaggle.json",
    "401",
    "unauthorized",
)


# ---------------------------------------------------------------- talking


def heading(text: str) -> None:
    print(f"\n== {text} ==")


def ok(text: str) -> None:
    print(f"  [ok] {text}")


def warn(text: str) -> None:
    print(f"  [!]  {text}")


def info(text: str) -> None:
    print(f"       {text}")


def _read(prompt: str) -> str | None:
    """One line from the keyboard, or None once there is no more input.

    With no keyboard (input piped in, or run from another program), every
    later question takes its default, so the installer can never loop.
    """
    global ASSUME_DEFAULTS
    try:
        return input(prompt)
    except EOFError:
        print()
        ASSUME_DEFAULTS = True
        return None


def ask(question: str, default: str = "") -> str:
    """Free-text answer; the default when the user just presses Enter."""
    if ASSUME_DEFAULTS:
        return default
    hint = f" [{default}]" if default else ""
    answer = _read(f"  ? {question}{hint}: ")
    return (answer or "").strip().strip('"').strip("'") or default


def confirm(question: str, default: bool = True) -> bool:
    if ASSUME_DEFAULTS:
        return default
    answer = (_read(f"  ? {question} {'[Y/n]' if default else '[y/N]'} ") or "").strip().lower()
    return default if not answer else answer.startswith("y")


def choose(question: str, options: list[str], default: int = 1, unattended: int | None = None) -> int:
    """Numbered menu; returns the chosen number (1-based).

    `unattended` is the choice made when nobody is there to answer
    (--yes, or no keyboard input), if it should differ from `default`.
    """
    print(f"  ? {question}")
    for i, option in enumerate(options, start=1):
        print(f"      {i}. {option}")
    while True:
        answer = ask("Choose a number", str(default))
        if ASSUME_DEFAULTS:
            return unattended or default
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer)
        warn(f"Please type a number from 1 to {len(options)}.")


def run(*args: str) -> int:
    """Run a command inside this environment, showing its output."""
    return subprocess.run([sys.executable, *args], cwd=ROOT, check=False).returncode


def run_quietly(*args: str) -> tuple[int, str]:
    """Run a command inside this environment; return its exit code and output."""
    done = subprocess.run(
        [sys.executable, *args], cwd=ROOT, check=False, capture_output=True, text=True
    )
    return done.returncode, done.stdout + done.stderr


# ---------------------------------------------------------------- steps


def check_surroundings() -> None:
    heading("Checking your setup")
    ok(f"Python {sys.version.split()[0]} in {Path(sys.prefix)}")
    if os.environ.get("CONDA_PREFIX") or os.environ.get("CONDA_DEFAULT_ENV"):
        warn("An Anaconda environment is active. It isn't used by this project, but")
        info("mixing the two makes it unclear which Python runs. Before working on the")
        info("project, run `conda deactivate` until no (base) shows in your prompt.")
    if "onedrive" in str(ROOT).lower():
        warn(f"The project is inside a OneDrive folder ({ROOT}).")
        info("Syncing the .venv folder is slow and can lock files. Consider moving the")
        info("repo to a folder that isn't synced, such as C:\\projects.")


def have_data() -> bool:
    return (DATA / "train.json").exists() and (DATA / "test.json").exists()


def unzip_everything() -> None:
    """Unpack the download, and any zips inside it, into data/."""
    for _ in range(2):  # the download may hold train.json.zip and test.json.zip
        for archive in sorted(DATA.glob("*.zip")):
            with zipfile.ZipFile(archive) as z:
                z.extractall(DATA)
            archive.unlink()
            ok(f"Unzipped {archive.name}")


def write_private(target: Path, data: bytes) -> None:
    """Write a secret file that only this user can read, from the first byte."""
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "nt":  # Windows keeps files in the user folder private already
        target.write_bytes(data)
        return
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        os.fchmod(fd, 0o600)  # also when the file already existed with wider access
        f.write(data)


def save_api_token() -> bool:
    """Save an API token pasted from Kaggle's settings page where the Kaggle tool reads it."""
    info(f"On {TOKEN_URL}, under API, click 'Generate New Token' and copy it.")
    token = ask("Paste the token here (Enter to go back)")
    if not token:
        return False
    # The Kaggle tool reads tokens from ~/.kaggle whatever KAGGLE_CONFIG_DIR says.
    target = Path.home() / ".kaggle" / "access_token"
    write_private(target, (token + "\n").encode())
    ok(f"Saved the token to {target}")
    return True


def install_legacy_key() -> bool:
    """Copy an older-style kaggle.json key file where the Kaggle tool reads it."""
    target = Path(os.environ.get("KAGGLE_CONFIG_DIR") or Path.home() / ".kaggle") / "kaggle.json"
    downloads = Path.home() / "Downloads" / "kaggle.json"
    while True:
        default = str(downloads) if downloads.exists() else ""
        answer = ask("Path to kaggle.json (Enter to go back)", default)
        if not answer:
            return False
        source = Path(answer).expanduser()
        if source.is_dir():
            source = source / "kaggle.json"
        if source.is_file():
            write_private(target, source.read_bytes())
            ok(f"Copied the key to {target}")
            return True
        warn(f"No file at {source}.")


def log_in_to_kaggle() -> bool:
    """Let the user sign the Kaggle tool in. True once they have tried a way."""
    choice = choose(
        "The Kaggle tool isn't signed in to your account. How do you want to sign in?",
        [
            "In my web browser (easiest)",
            "Paste an API token from my Kaggle settings page",
            "Use a kaggle.json file I already downloaded",
            "Go back",
        ],
        unattended=4,
    )
    if choice == 1:
        info("Follow the steps the Kaggle tool shows; it opens or prints a link to sign in.")
        return run("-m", "kaggle", "auth", "login") == 0
    if choice == 2:
        return save_api_token()
    if choice == 3:
        return install_legacy_key()
    return False


def download_data() -> bool:
    DATA.mkdir(exist_ok=True)
    tried_signing_in = False
    while True:
        print("  Downloading from Kaggle (about 4 MB)...")
        code, output = run_quietly(
            "-m", "kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(DATA)
        )
        if code == 0:
            unzip_everything()
            if have_data():
                return True
            warn("The download didn't contain train.json and test.json:")
            info(output.strip()[-500:])
            return False
        text = output.lower()
        if any(sign in text for sign in NOT_SIGNED_IN):
            if tried_signing_in:
                warn("Kaggle didn't accept those sign-in details. Try another way, or a new token.")
            if not log_in_to_kaggle():
                return False
            tried_signing_in = True
            continue  # signed in: try the download again
        if "403" in text or "forbidden" in text or "rules" in text:
            warn("Kaggle refused the download: your account hasn't accepted the")
            info(f"competition rules yet. Open {RULES_URL},")
            info("click 'Late Submission' or 'Join Competition', accept the rules, then")
            # Retry only on a real "yes": with nobody answering (--yes, or the
            # keyboard input ran out at this question) it would retry forever.
            again = not ASSUME_DEFAULTS and confirm("Try the download again?")
            if again and not ASSUME_DEFAULTS:
                continue
            return False
        warn("The download failed. The Kaggle tool said:")
        for line in output.strip().splitlines()[-8:]:
            info(line)
        return False


def get_data() -> bool:
    heading("Step 1: Kaggle data")
    if have_data():
        ok("data/train.json and data/test.json are already there.")
        return True
    while True:
        choice = choose(
            "The competition data isn't in data/ yet. How do you want to get it?",
            [
                "Download it with my Kaggle account",
                "I already have train.json and test.json; I'll copy them in",
                "Skip for now",
            ],
            unattended=3,
        )
        if choice == 3:
            warn("Skipped. Run setup again once you have the data.")
            return False
        if choice == 1 and download_data():
            ok("Data downloaded.")
            return True
        if choice == 2:
            DATA.mkdir(exist_ok=True)
            info(f"Copy train.json and test.json (or the zip Kaggle gave you) into {DATA}")
            ask("Press Enter when they're there")
            unzip_everything()
            if have_data():
                ok("Found them.")
                return True
            missing = [n for n in ("train.json", "test.json") if not (DATA / n).exists()]
            warn(f"Still missing: {', '.join(missing)}")


def clean_data() -> None:
    heading("Step 2: Cleaning the recipes")
    # Imported here, after `uv sync`, so a broken install shows up as a clear step.
    from whats_cooking import clean
    from whats_cooking.features import _is_fresh

    processed = [DATA / "processed" / f"{n}.json" for n in ("train", "test")]
    if all(p.exists() and _is_fresh(p, DATA / p.name) for p in processed):
        ok("data/processed/ is up to date.")
        return
    print("  Cleaning train and test (about 20 seconds)...")
    clean.main(DATA)
    ok("Wrote data/processed/train.json and test.json")


def run_tests() -> None:
    heading("Step 3: Checking everything works")
    if not confirm("Run the test suite? (about 10 seconds)"):
        return
    if run("-m", "pytest", "-q", "-p", "no:cacheprovider") == 0:
        ok("All tests passed.")
    else:
        warn("Some tests failed; send the output above to the team.")


def next_steps() -> None:
    heading("Done")
    python = ".venv\\Scripts\\python.exe" if os.name == "nt" else ".venv/bin/python"
    info("Open the notebooks with:   uv run jupyter lab")
    info(f"In VS Code, pick {python} as the notebook kernel.")
    info("After a `git pull`, run setup again to pick up new packages or cleaning.")
    if confirm("Open Jupyter Lab now?", default=False):
        info("Starting Jupyter Lab; press Ctrl+C in this window to stop it.")
        try:
            run("-m", "jupyter", "lab")
        except KeyboardInterrupt:
            pass


def main() -> None:
    global ASSUME_DEFAULTS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yes", action="store_true", help="take the default answer everywhere")
    ASSUME_DEFAULTS = parser.parse_args().yes
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the tools' output

    print("What's Cooking: project setup")
    check_surroundings()
    if get_data():
        clean_data()
    run_tests()
    next_steps()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run setup again to carry on where you left off.")
        sys.exit(1)
