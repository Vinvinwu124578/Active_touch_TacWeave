"""Fetch the exact upstream mesh assets without installing the old simulator stack."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / "vendor" / "tactile_gym"
COMMIT = "e83ac969aac6e19d9106896acd051dc3ca2d411f"
UPSTREAM = "https://github.com/ac-93/tactile_gym.git"
ASSETS = (
    "tactile_gym/assets/robot_assets/ur5",
    "tactile_gym/assets/robot_assets/tactip/standard_tactip",
)


def git(*args, cwd=ROOT, capture=False):
    return subprocess.run(["git", *args], cwd=cwd, check=True, text=True,
                          capture_output=capture).stdout


def main():
    if not CHECKOUT.exists():
        CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        git("clone", "--no-checkout", "--filter=blob:none", UPSTREAM, str(CHECKOUT))
        git("sparse-checkout", "set", *ASSETS, cwd=CHECKOUT)
        git("checkout", "--detach", COMMIT, cwd=CHECKOUT)
    else:
        revision = git("rev-parse", "HEAD", cwd=CHECKOUT, capture=True).strip()
        if revision != COMMIT or not all((CHECKOUT / folder).is_dir() for folder in ASSETS):
            raise SystemExit(f"Existing checkout at {CHECKOUT} is not the expected asset revision. "
                             "Move it aside or set TACTILE_GYM_ASSETS to a compatible asset directory.")
    print(f"Tactile Gym assets ready at {CHECKOUT / 'tactile_gym' / 'assets'}")


if __name__ == "__main__":
    main()
