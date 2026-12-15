"""ASJP・Grambank・Glottolog（CLDF）を固定したタグで data/raw に取得する。

Wikidataの話者数は pipeline.speakers で別に取得する。
"""
import subprocess

from .config import RAW, SOURCES


def fetch_repo(name: str, url: str, tag: str) -> None:
    dest = RAW / name
    if dest.exists():
        current = subprocess.run(
            ["git", "-C", str(dest), "describe", "--tags", "--exact-match"],
            capture_output=True, text=True,
        ).stdout.strip()
        if current == tag:
            print(f"{name}: {tag} は取得済み")
            return
        raise SystemExit(f"{dest} に別の版 ({current or '不明'}) があります。削除してから再実行してください。")
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", tag, url, str(dest)],
        check=True,
    )
    print(f"{name}: {tag} を取得")


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, tag) in SOURCES.items():
        fetch_repo(name, url, tag)


if __name__ == "__main__":
    main()
