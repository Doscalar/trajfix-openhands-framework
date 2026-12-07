"""Look up a public GitHub repository identity. This tool reads repository metadata only."""
import argparse
import json
import re
import urllib.parse
import urllib.request


def github_identity(name):
    name = name.casefold()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name):
        raise ValueError("Expected owner/repo")
    url = "https://api.github.com/repos/" + urllib.parse.quote(name, safe="/")
    request = urllib.request.Request(url, headers={"User-Agent": "trajfix-repository-identity"})
    with urllib.request.urlopen(request, timeout=20) as reply:
        obj = json.load(reply)
    return {"requested": name, "canonical": obj["full_name"].casefold(), "github_id": int(obj["id"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    print(json.dumps(github_identity(parser.parse_args().repo), sort_keys=True))
