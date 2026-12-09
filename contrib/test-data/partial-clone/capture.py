#!/usr/bin/env python3
# Copyright 2026 The Jujutsu Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Capture Git's external formats, without running jj or compiling anything.

Run with --scratch on disposable storage. samples.json keeps unmodified bytes,
argv, input, status, Git version, and trace2 events. No human error text is parsed.
"""

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git", default="git")
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    git = shutil.which(args.git)
    if git is None:
        parser.error("--git must name an executable")
    args.scratch.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_AUTHOR_NAME="Fixture", GIT_COMMITTER_NAME="Fixture",
               GIT_AUTHOR_EMAIL="fixture@example.invalid",
               GIT_COMMITTER_EMAIL="fixture@example.invalid",
               GIT_AUTHOR_DATE="2001-01-01T00:00:00Z",
               GIT_COMMITTER_DATE="2001-01-01T00:00:00Z", LC_ALL="C")
    samples = {}
    git_paths = []
    for candidate in (git, os.path.realpath(git), "/usr/bin/git"):
        if candidate and candidate not in git_paths:
            git_paths.append(candidate)

    with tempfile.TemporaryDirectory(prefix="git-shapes-", dir=args.scratch) as root:
        root = Path(root)
        root_prefixes = []
        for prefix in (str(root), str(root.resolve())):
            if prefix and prefix not in root_prefixes:
                root_prefixes.append(prefix)

        def normalize_text(text, normalize_git=False):
            for prefix in root_prefixes:
                text = text.replace(prefix, "<scratch>")
            if normalize_git:
                for candidate in git_paths:
                    text = text.replace(candidate, "git")
            return text

        def normalize_stderr(raw):
            for prefix in root_prefixes:
                raw = raw.replace(prefix.encode(), b"<scratch>")
            return raw

        def normalize_trace2(text):
            lines = []
            for line in normalize_text(text, normalize_git=True).splitlines():
                event = json.loads(line)
                if event.get("event") == "cmd_ancestry" and isinstance(event.get("ancestry"), list):
                    ancestry = event["ancestry"]
                    if "python3" in ancestry:
                        event["ancestry"] = ancestry[:ancestry.index("python3") + 1]
                    else:
                        event["ancestry"] = ancestry[:1]
                    lines.append(json.dumps(event, separators=(",", ":")))
                else:
                    lines.append(line)
            return "\n".join(lines) + ("\n" if text.endswith("\n") else "")

        def run(name, cwd, *argv, data=b"", extra=None, executable=git):
            result = subprocess.run([executable, *map(str, argv)], cwd=cwd,
                                    env=env | (extra or {}), input=data,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    timeout=30, check=False)
            command = [
                normalize_text(str(executable), normalize_git=True),
                *(normalize_text(str(arg)) for arg in argv),
            ]
            environment = {
                k: normalize_text(str(v))
                for k, v in (extra or {}).items()
            }
            record = dict(command=command, cwd=normalize_text(str(cwd)),
                          environment=environment,
                          stdin_base64=base64.b64encode(data).decode(),
                          status=result.returncode,
                          stdout_base64=base64.b64encode(result.stdout).decode(),
                          stderr_base64=base64.b64encode(normalize_stderr(result.stderr)).decode())
            if name:
                samples[name] = record
            return result.stdout.strip()

        source = root / "source"
        source.mkdir()
        run(None, source, "init", "-b", "E")
        run(None, source, "config", "uploadpack.allowFilter", "true")
        run(None, source, "commit", "--allow-empty", "-m", "E")
        run(None, source, "checkout", "-b", "X")
        (source / "space name").write_bytes(b"first\nsecond\nthird\n")
        (source / "caf\u00e9").mkdir()  # codespell:ignore caf
        (source / "caf\u00e9" / "f").write_bytes(b"nested\n")  # codespell:ignore caf
        run(None, source, "add", ".")
        run(None, source, "commit", "-m", "X")
        blob = run(None, source, "rev-parse", "X:space name").decode()
        tree = run(None, source, "rev-parse", "X^{tree}").decode()
        run("ls-tree", source, "ls-tree", "-rz", "--full-tree", "X")
        run(None, source, "checkout", "E")
        missing = "1234567890123456789012345678901234567890"

        def clone(name, filter_name="blob:none"):
            path = root / name
            run(None, root, "clone", "--filter=" + filter_name,
                "--no-checkout", source.as_uri(), path)
            return path

        cold = clone("inventory")
        run("rev-list", cold, "rev-list", "--objects", "--missing=print", "--all",
            extra={"GIT_NO_LAZY_FETCH": "1"})
        run("config", cold, "config", "--null", "--list", "--includes")
        trace = root / "trace.jsonl"
        run("fetch-success", cold, "-c", "fetch.negotiationAlgorithm=noop",
            "fetch", "origin", "--no-tags", "--no-write-fetch-head",
            "--recurse-submodules=no", "--filter=blob:none", "--stdin",
            data=(blob + "\n").encode(), extra={"GIT_TRACE2_EVENT": str(trace)})
        samples["fetch-success"]["trace2"] = normalize_trace2(trace.read_text())
        unreachable = clone("unreachable")
        run(None, unreachable, "remote", "set-url", "origin", root / "absent")
        run("fetch-unreachable", unreachable, "-c", "fetch.negotiationAlgorithm=noop",
            "fetch", "origin", "--no-tags", "--no-write-fetch-head",
            "--recurse-submodules=no", "--filter=blob:none", "--stdin",
            data=(blob + "\n").encode())
        run("fetch-unavailable", cold, "-c", "fetch.negotiationAlgorithm=noop",
            "fetch", "origin", "--no-tags", "--no-write-fetch-head",
            "--recurse-submodules=no", "--filter=blob:none", "--stdin",
            data=(missing + "\n").encode())
        refusing = root / "refuse"
        refusing.write_text("#!/bin/sh\ncat >/dev/null\nprintf 'fixture refuses retrieval\\n' >&2\nexit 73\n")
        refusing.chmod(0o755)
        run("refusing-executable", cold, "fetch", "origin", "--stdin",
            data=(blob + "\n").encode(), executable=str(refusing))
        for name, reachable in [("classification-reachable", True),
                                ("classification-unreachable", False)]:
            path = clone(name)
            if not reachable:
                run(None, path, "remote", "set-url", "origin", root / "absent")
            trace = root / (name + ".trace")
            run(name, path, "cat-file", "--batch-check",
                data=(missing + "\n" + blob + "\n").encode(),
                extra={"GIT_TRACE2_EVENT": str(trace)})
            samples[name]["trace2"] = normalize_trace2(trace.read_text())
        path = clone("classification-refmap")
        run(None, path, "config", "--add", "remote.origin.fetch",
            "+" + blob + ":refs/fixture/exact-oid")
        before = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
        run("classification-refmap-failed-batch", path, "-c", "fetch.negotiationAlgorithm=noop",
            "fetch", "origin", "--no-tags", "--no-write-fetch-head",
            "--recurse-submodules=no", "--filter=blob:none", "--refmap=", "--stdin",
            data=(missing + "\n" + blob + "\n").encode())
        run("classification-refmap", path, "cat-file", "--batch-check",
            data=(missing + "\n" + blob + "\n").encode())
        after = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
        samples["classification-refmap"]["refs_before_base64"] = base64.b64encode(before).decode()
        samples["classification-refmap"]["refs_after_base64"] = base64.b64encode(after).decode()
        path = clone("tree", "tree:0")
        run("classification-tree", path, "cat-file", "--batch-check",
            data=(tree + "\n").encode())
        for name, filter_name, present_first in [
            ("classification-local-cold", "blob:none", False),
            ("classification-local-present", "blob:none", True),
            ("classification-local-tree", "tree:0", False),
        ]:
            path = clone(name, filter_name)
            requested = tree if filter_name == "tree:0" else blob
            if present_first:
                run(None, path, "cat-file", "--batch-check", data=(requested + "\n").encode())
            run(None, path, "config", "--add", "remote.origin.fetch",
                "+" + requested + ":refs/fixture/local-classifier")
            before = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
            trace = root / (name + ".trace")
            run(name, path, "cat-file", "--batch-check",
                data=(missing + "\n" + requested + "\n").encode(),
                extra={"GIT_ALLOW_PROTOCOL": "", "GIT_TRACE2_EVENT": str(trace)})
            after = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
            samples[name]["refs_before_base64"] = base64.b64encode(before).decode()
            samples[name]["refs_after_base64"] = base64.b64encode(after).decode()
            samples[name]["trace2"] = normalize_trace2(trace.read_text())
        for name, requested, filter_name, hydrate, unreachable in [
            ("classification-single-unpromised", missing, "blob:none", False, False),
            ("classification-single-promised", blob, "blob:none", False, True),
            ("classification-single-present", blob, "blob:none", True, False),
            ("classification-single-tree", tree, "tree:0", False, False),
        ]:
            path = clone(name, filter_name)
            if hydrate:
                run(None, path, "cat-file", "--batch-check", data=(requested + "\n").encode())
            if unreachable:
                run(None, path, "remote", "set-url", "origin", root / "absent")
            run(None, path, "config", "--add", "remote.origin.fetch",
                "+" + requested + ":refs/fixture/per-id-classifier")
            before = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
            trace = root / (name + ".trace")
            run(name, path, "cat-file", "--batch-check", data=(requested + "\n").encode(),
                extra={"GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "0", "GIT_TRACE2_EVENT": str(trace)})
            after = run(None, path, "for-each-ref", "--format=%(refname) %(objectname)")
            samples[name]["refs_before_base64"] = base64.b64encode(before).decode()
            samples[name]["refs_after_base64"] = base64.b64encode(after).decode()
            samples[name]["trace2"] = normalize_trace2(trace.read_text())
        version = subprocess.check_output([git, "--version"]).decode().strip()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(git_version=version, samples=samples),
                                          indent=2, ensure_ascii=False) + "\n")
        for name in ("classification-single-unpromised", "classification-single-promised",
                     "classification-single-present", "classification-single-tree"):
            args.output.with_name(name + ".stdout").write_bytes(
                base64.b64decode(samples[name]["stdout_base64"]))


if __name__ == "__main__":
    main()
