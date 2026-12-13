"""Copy this project's committed code into a Halo checkout, for the competition's repositories.

    python3 export_competition.py --dest ../../halo-private/occupations [--rev HEAD]

Takes the halo/ folder at a commit (git archive, so only committed files), leaves out what reads or
describes private documents (the style profiles and their tests, the privacy audit) and every built
output, takes the profile lines out of the README, replaces --dest with the result and checks the
competition's rules: no symbolic link, no file over 10 MB, no nested repository. The source data
(ESCO, O*NET) and built rows are never copied: they are linked from the README and NOTICE.
"""
import argparse
import io
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# COBRA's builders stay private (workspace decision 0132, ruling 6: data and method only): brdata/, the demo's
# COBRA embedder and their tests, and the README's section on them. So do the CBO mapping tools, the job-ad
# title harvester and the OpenAI runner, which are not part of the entry (the founder, 2026-12-13), with their
# tests and the README's sections on them.
LEAVE_OUT = ("out/", "profile/", "tests/audit_privacy.py", "tests/test_profile_cv.py",
             "tests/test_profile_vacancy.py", "brdata/", "train/cobra_modal.py", "tests/test_brdata.py",
             "official/cbo.py", "official/cbo_choose.py", "official/cbo_reverse.py", "official/br_titles.py",
             "train/cbo_modal.py", "train/openai_generate.py", "tests/test_cbo.py", "tests/test_cbo_choose.py",
             "tests/test_cbo_reverse.py", "tests/test_br_titles.py", "tests/test_openai_generate.py")
MAX_FILE = 10 * 1024 * 1024
README_DROP = (
    re.compile(r"^- \*\*Style profiles\*\*.*?(?=^- \*\*)", re.S | re.M),
    re.compile(r"^    python3 -m profile\.\w+\n", re.M),
    re.compile(r"^## The open Brazilian dataset.*?(?=^## )", re.S | re.M),
    re.compile(r"^## Brazil's CBO 2002 to ISCO-08.*?(?=^## )", re.S | re.M),
    re.compile(r"^One exception \(the founder, 2026-12-12\): the Brazilian job-ad titles.*?(?=^## )", re.S | re.M),
)


def export(rev, dest):
    data = subprocess.run(["git", "-C", str(HERE.parent), "archive", "--format=tar", rev, "halo"],
                          check=True, capture_output=True).stdout
    # --dest is replaced whole, so it must be the export's own folder, never a repository or this one
    if dest.name != "occupations" or (dest / ".git").exists() or dest in HERE.parents or dest == HERE:
        raise SystemExit(f"refused: --dest must be a folder named occupations inside a checkout, not {dest}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    kept, total = 0, 0
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            rel = m.name[len("halo/"):]
            path = rel + "/" if m.isdir() else rel   # a folder's entry has no trailing slash
            if not rel or any(path.startswith(x) for x in LEAVE_OUT):
                continue
            if m.issym() or m.islnk():
                raise SystemExit(f"refused: {rel} is a link")
            if rel.split("/")[-1] == ".git":
                raise SystemExit(f"refused: {rel} is a repository")
            if m.isdir():
                (dest / rel).mkdir(parents=True, exist_ok=True)
                continue
            if m.size > MAX_FILE:
                raise SystemExit(f"refused: {rel} is over 10 MB")
            body = tar.extractfile(m).read()
            if rel == "README.md":
                text = body.decode("utf-8")
                for pattern in README_DROP:
                    text = pattern.sub("", text)
                body = text.encode("utf-8")
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(body)
            kept, total = kept + 1, total + len(body)
    return kept, total


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--dest", required=True)
    p.add_argument("--rev", default="HEAD")
    a = p.parse_args(argv)
    kept, total = export(a.rev, Path(a.dest).resolve())
    print(f"{kept} files, {total / 1e6:.1f} MB, from {a.rev}, in {a.dest}")


if __name__ == "__main__":
    sys.exit(main())
