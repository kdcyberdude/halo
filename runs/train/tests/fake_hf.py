"""The installed `hf` CLI with a local directory in place of the bucket service, and runs/train/hf_trainer.py with a
local directory in place of the Hub's model repos (FakeRepoApi), for test_hf_sync.py.

Argument parsing, the sync plan (filters, the size / modification-time comparison, the missing-prefix case) and `cp` are
huggingface_hub's own code; only the four storage calls below are replaced. No network call is made.

  FAKE_HF_ROOT   the buckets: <root>/<namespace>/<bucket>/<path>
  FAKE_HF_LOG    a file that gets one JSON line per storage call: {"op": "upload"|"download", "paths": [...]}
  FAKE_HF_FAIL   a regular expression matched against "upload:<bucket path>" / "download:<bucket path>"; the transfer
                 fails at the first matching file. Files before it are done (the real batch call is not
                 transactional), and a failed download leaves a file of the right size and wrong content behind, the
                 worst a killed transfer could leave. For a model repo: "commit:<repo path>" (nothing of the commit
                 is applied) and "snapshot:<repo path>".
  FAKE_HF_REPOS  the model repos: <root>/<user>/<name>/<path>

As `fake_hf.py ... hf_trainer.py state-push|state-restore` (the test's stand-in for `uv run`) it runs hf_trainer's
command on FakeRepoApi.
"""
import fnmatch
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_UPDATE_CHECK", "1")  # read when huggingface_hub is imported

import httpx  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from huggingface_hub._buckets import BucketFile  # noqa: E402
from huggingface_hub.cli.hf import main  # noqa: E402
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError  # noqa: E402

ROOT = Path(os.environ.get("FAKE_HF_ROOT", "."))
FAIL = os.environ.get("FAKE_HF_FAIL")


def log(op: str, paths: list[str]) -> None:
    if os.environ.get("FAKE_HF_LOG"):
        with open(os.environ["FAKE_HF_LOG"], "a") as f:
            f.write(json.dumps({"t": time.time(), "op": op, "paths": paths}) + "\n")


def cut(op: str, path: str) -> bool:
    return bool(FAIL and re.search(FAIL, f"{op}:{path}"))


def list_bucket_tree(self, bucket_id, prefix=None, *, recursive=None, token=None):
    base = ROOT / bucket_id
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base).as_posix()
        if not p.is_file() or (prefix and not rel.startswith(prefix)):
            continue
        st = p.stat()
        item = BucketFile(type="file", path=rel, size=st.st_size, xetHash="fake")
        item.mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        yield item


def batch_bucket_files(self, bucket_id, *, add=None, copy=None, delete=None, token=None):
    done = []
    try:
        for source, dest in add or []:
            if cut("upload", dest):
                raise ConnectionError(f"fake: upload of {dest} cut")
            target = ROOT / bucket_id / dest
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")  # a file appears in a bucket whole
            if isinstance(source, bytes):
                part.write_bytes(source)
            else:
                shutil.copy2(source, part)  # the bucket records the local file's modification time (_BucketAddFile)
            os.replace(part, target)
            done.append(dest)
        for path in delete or []:
            (ROOT / bucket_id / path).unlink(missing_ok=True)
    finally:
        log("upload", done)


def download_bucket_files(self, bucket_id, files, *, raise_on_missing_files=False, token=None):
    done = []
    try:
        for remote, local in files:
            path = remote.path if isinstance(remote, BucketFile) else remote
            source = ROOT / bucket_id / path
            if not source.is_file():
                if raise_on_missing_files:
                    raise EntryNotFoundError(f"1 file(s) not found in bucket '{bucket_id}': {path}")
                continue
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            if cut("download", path):
                Path(local).write_bytes(b"\0" * source.stat().st_size)
                raise ConnectionError(f"fake: download of {path} cut")
            shutil.copyfile(source, local)
            done.append(path)
    finally:
        log("download", done)


def bucket_info(self, bucket_id, *, token=None):
    raise RuntimeError("fake: no bucket service")


class FakeRepoApi:
    """The four Hub calls hf_trainer's state functions make. A commit is applied whole or not at all, as on the Hub."""

    def __init__(self, root, fail: str | None = None):
        self.root, self.fail, self.commits = Path(root), fail, []

    def cut(self, op: str, path: str) -> bool:
        return bool(self.fail and re.search(self.fail, f"{op}:{path}"))

    def create_repo(self, repo_id, *, repo_type=None, exist_ok=False):
        (self.root / repo_id).mkdir(parents=True, exist_ok=exist_ok)

    def list_repo_files(self, repo_id, *, repo_type=None):
        base = self.root / repo_id
        if not base.is_dir():
            raise RepositoryNotFoundError(f"fake: no repo {repo_id}", response=httpx.Response(404, request=httpx.Request("GET", "http://fake.invalid")))
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())

    def create_commit(self, repo_id, operations, *, commit_message, repo_type=None):
        self.list_repo_files(repo_id)
        for op in operations:
            if self.cut("commit", op.path_in_repo):
                raise ConnectionError(f"fake: commit cut at {op.path_in_repo}")
        for op in operations:
            target = self.root / repo_id / op.path_in_repo
            target.parent.mkdir(parents=True, exist_ok=True)
            src = op.path_or_fileobj
            target.write_bytes(src if isinstance(src, bytes) else Path(src).read_bytes())
        self.commits.append([op.path_in_repo for op in operations])
        log("commit", [op.path_in_repo for op in operations])

    def snapshot_download(self, repo_id, *, repo_type=None, local_dir, allow_patterns):
        for rel in self.list_repo_files(repo_id):
            if any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns):
                if self.cut("snapshot", rel):
                    raise ConnectionError(f"fake: download of {rel} cut")
                (Path(local_dir) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.root / repo_id / rel, Path(local_dir) / rel)
        return str(local_dir)


if __name__ == "__main__" and any(a.endswith("hf_trainer.py") for a in sys.argv):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import hf_trainer
    hf_trainer.HfApi = lambda token=None: FakeRepoApi(os.environ["FAKE_HF_REPOS"], FAIL)
    hf_trainer.main(sys.argv[-1:])
elif __name__ == "__main__":
    HfApi.list_bucket_tree = list_bucket_tree
    HfApi.batch_bucket_files = batch_bucket_files
    HfApi.download_bucket_files = download_bucket_files
    HfApi.bucket_info = bucket_info
    sys.argv[0] = "hf"
    main()
