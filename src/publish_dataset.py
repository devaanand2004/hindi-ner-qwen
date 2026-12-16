"""Local preflight by default. Release only after explicit user approval and license review."""

import argparse
import hashlib
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import (
    CommitOperationAdd,
    DatasetCard,
    HfApi,
    get_token,
    hf_hub_download,
)

from .common import A, H, read, save, sha

ALLOWED = {"README.md", "data/train.parquet", "data/validation.parquet"}


def preflight(release=False):
    plan = read(A / "publication.json")
    checked = read(A / "verified.json")
    if checked["export"] != sha(A / "exports.json"):
        raise ValueError("Run validation first")
    approved = read(A / "exports.json")["files"]
    if {x.relative_to(H).as_posix() for x in H.rglob("*") if x.is_file()} != ALLOWED:
        raise ValueError("Unexpected publication contents")
    payload = {}
    for name in sorted(ALLOWED):
        p = H / name
        if p.is_symlink() or not p.resolve().is_relative_to(H.resolve()):
            raise ValueError("Indirect file refused")
        payload[name] = p.read_bytes()
        if (
            name != "README.md"
            and not sha(p) == approved[p.as_posix()] == plan["files"][name]
        ):
            raise ValueError("Changed data")
    card = payload["README.md"].decode()
    if re.search(r"hf_[A-Za-z0-9]{12,}|\b[A-Za-z]:[\\/]|/home/|/Users/", card):
        raise ValueError("Inspect card for secrets or private paths")
    metadata = DatasetCard.load(str(H / "README.md")).data.to_dict()
    if release and ("Redistribution is on hold" in card or not metadata.get("license")):
        raise ValueError(
            "Update the license notice and metadata after documented review"
        )
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    p.add_argument("--repo")
    p.add_argument("--confirm-destination")
    p.add_argument("--rights-evidence", type=Path)
    p.add_argument("--approved-card-sha256")
    args = p.parse_args()
    files = preflight(args.publish)
    digest = hashlib.sha256(files["README.md"]).hexdigest()
    print(
        "Preflight passed. Card SHA-256",
        digest,
        "Credentials present",
        bool(get_token()),
    )
    if not args.publish:
        return
    if (
        not args.repo
        or not re.fullmatch(r"[A-Za-z0-9_-]+/[a-zA-Z0-9_.-]+", args.repo)
        or args.confirm_destination != args.repo
    ):
        raise ValueError("Require the exact approved owner/name twice")
    if (
        not args.rights_evidence
        or not args.rights_evidence.read_text(encoding="utf8").strip()
        or digest != args.approved_card_sha256
    ):
        raise ValueError("Missing rights evidence or unapproved card")
    if not get_token():
        raise ValueError("Authenticate first")
    api = HfApi(endpoint="https://huggingface.co", token=True)
    if api.whoami()["name"] != args.repo.split("/")[0]:
        raise ValueError("Owner mismatch")
    api.create_repo(
        repo_id=args.repo, repo_type="dataset", private=False, exist_ok=False
    )
    commit = api.create_commit(
        repo_id=args.repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=k, path_or_fileobj=v)
            for k, v in files.items()
        ],
        commit_message="Publish reviewed Hindi NER sample",
    )
    verified = {}
    for name, contents in files.items():
        f = hf_hub_download(
            repo_id=args.repo,
            repo_type="dataset",
            filename=name,
            revision=commit.oid,
            force_download=True,
            token=False,
            endpoint="https://huggingface.co",
        )
        if sha(f) != hashlib.sha256(contents).hexdigest():
            raise ValueError("Published bytes differ")
        if name.endswith(".parquet"):
            remote = pq.read_table(f)
            if not remote.equals(pq.read_table(H / name)):
                raise ValueError("Published data differ")
            verified[name] = len(remote)
    save(
        A / "published_receipt.json",
        dict(repo=args.repo, revision=commit.oid, verified=verified),
    )
    print("Verified public files", verified)


if __name__ == "__main__":
    main()

