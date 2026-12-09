"""Inside the disposable official image. Only public checkout and OpenHands tools are mounted."""
import subprocess
import sys

sys.path.insert(0, "/run/trajfix")
from actor_worker import Checkout
from runtime_common import serve

workdir, suite, base = sys.argv[1:]
if suite == "pro":
    # Scale's v1 runner starts from this exact commit.
    subprocess.run(["git", "-C", workdir, "checkout", "--quiet", "--detach", base], check=True)
    subprocess.run(["git", "-C", workdir, "reset", "--hard", "--quiet", base], check=True)
head = subprocess.check_output(["git", "-C", workdir, "rev-parse", "HEAD"], text=True).strip()
if suite == "pro" and head != base:
    raise ValueError("Scale checkout differs from the released revision")
sys.argv = ["actor_worker.py", head, workdir, "v21"]
serve(Checkout)
