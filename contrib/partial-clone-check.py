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

"""Real-process partial-clone checks for jj. Run as a non-root user.

Every case retains commands, raw output, cold inventories, shim records, trace2,
and exact comparisons under --output. An assertion failure is never a skip.
External format samples and their capture producer are in test-data/partial-clone.
"""

import argparse
import base64
import contextlib
import functools
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse


CASES = (
    "F-new", "F-edit", "F-merge-clean", "F-merge-conflict", "F-rebase",
    "F-similarity", "F-file-show", "F-update-stale", "F-tree-cold",
    "B-checkout", "B-fold", "B-tree-merger", "B-fold-virtual-paths",
    "B-rewrite-virtual-paths", "B-rule-overrides-virtual-paths", "G-declarations",
    "G-invalid-promisor", "G-fallback", "G-shared", "G-isolation", "E-no-progress", "E-unreachable",
    "E-local-missing", "E-corrupt", "E-permission", "F-vb-unpromised",
    "E-vb-promised", "E-vb-promised-no-lazy-fetch", "E-stderr", "S-sparse",
)
OID = re.compile(rb"[0-9a-f]{40}|[0-9a-f]{64}")
FETCH_OPTIONS = ("--no-tags", "--no-write-fetch-head", "--recurse-submodules=no",
                 "--filter=blob:none", "--refmap=", "--stdin")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


@functools.cache
def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as executable:
        for chunk in iter(lambda: executable.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def parse_inventory(data):
    """rev-list --objects --missing=print; see captured rev-list sample."""
    present, missing = set(), set()
    for row in data.splitlines():
        if row.startswith(b"?"):
            require(OID.fullmatch(row[1:]), f"invalid missing row: {row!r}")
            missing.add(row[1:].decode())
        else:
            oid = row.partition(b" ")[0]
            require(OID.fullmatch(oid), f"invalid present row: {row!r}")
            present.add(oid.decode())
    return present, missing


def parse_tree(data):
    """ls-tree -rz --full-tree, not Git's quoted, newline-delimited format."""
    result = {}
    for row in data.split(b"\0"):
        if not row:
            continue
        metadata, sep, path = row.partition(b"\t")
        fields = metadata.split(b" ")
        require(sep and len(fields) == 3 and OID.fullmatch(fields[2]),
                f"invalid ls-tree record: {row!r}")
        mode, kind, oid = fields
        result[os.fsdecode(path)] = (mode.decode(), kind.decode(), oid.decode())
    return result


def parse_config(data):
    """config --null --list uses LF between key/value and NUL between rows."""
    result = []
    for row in data.split(b"\0"):
        if row:
            key, _, value = row.partition(b"\n")
            result.append((key.decode(), os.fsdecode(value)))
    return result


SHIM = r'''import base64, json, os, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
root = Path(os.environ["PC_SHIM_LOG"])
root.mkdir(parents=True, exist_ok=True)
mode = os.environ.get("PC_SHIM_MODE", "forward")
fetch = "fetch" in args and "--stdin" in args
classify = "cat-file" in args and "--batch-check" in args
data = sys.stdin.buffer.read() if (fetch or classify) and mode != "early-refuse" else None
record = dict(pid=os.getpid(), ppid=os.getppid(), argv=args, cwd=os.getcwd(),
              retrieval=fetch, classification=classify,
              stdin_base64=base64.b64encode(data or b"").decode(), mode=mode,
              allow_protocol=os.environ.get("GIT_ALLOW_PROTOCOL"),
              no_lazy_fetch=os.environ.get("GIT_NO_LAZY_FETCH"), started=time.monotonic())
path = root / (str(os.getpid()) + ".json")
path.write_text(json.dumps(record))
def ref_state():
    prefix = args[:args.index("fetch" if fetch else "cat-file")]
    real = os.environ["PC_REAL_GIT"]
    refs = subprocess.check_output([real, *prefix, "for-each-ref", "--format=%(refname) %(objectname)"])
    head_path = subprocess.check_output([real, *prefix, "rev-parse", "--git-path", "FETCH_HEAD"]).strip()
    head = Path(os.fsdecode(head_path))
    return dict(refs_base64=base64.b64encode(refs).decode(),
                fetch_head_base64=base64.b64encode(head.read_bytes()).decode() if head.exists() else None)
if fetch or classify:
    record["refs_before"] = ref_state()
env = os.environ.copy()
if (fetch or classify) and mode in ("refuse", "early-refuse"):
    status = 73
    out, err = b"", b"fixture refuses retrieval\n" + b"fixture stderr padding\n" * 8192
elif fetch and mode in ("no-progress", "failed-batch"):
    status = 0 if mode == "no-progress" else 73
    out, err = b"", b"fixture refuses retrieval\n" if status else b""
else:
    child = subprocess.Popen([os.environ["PC_REAL_GIT"], *args], env=env,
                             stdin=subprocess.PIPE if data is not None else None,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    record["child_pid"] = child.pid
    out, err = child.communicate(data)
    status = child.returncode
record.update(status=status, stdout_base64=base64.b64encode(out).decode(),
              stderr_base64=base64.b64encode(err).decode(), ended=time.monotonic())
if fetch or classify:
    record["refs_after"] = ref_state()
path.write_text(json.dumps(record))
sys.stdout.buffer.write(out)
sys.stderr.buffer.write(b"fixture fixed stderr\n" if mode == "fixed-stderr" else err)
sys.exit(status)
'''


def retrieval_processes(events, records):
    """Exclude only recorded classifiers' proven transport-blocked children."""
    names = {e["sid"]: e["name"] for e in events if e["event"] == "cmd_name"}
    starts = {e["sid"]: e.get("argv", []) for e in events if e["event"] == "start"}
    exits = {e["sid"]: e["code"] for e in events if e["event"] == "atexit"}
    exits.update({e["sid"]: e["code"] for e in events if e["event"] == "exit"})
    classifiers = {}
    for record in records:
        if (not record.get("classification") or record.get("allow_protocol") != ""
                or record.get("no_lazy_fetch") != "0" or "child_pid" not in record
                or "status" not in record):
            continue
        for sid, name in names.items():
            pid = re.search(r"-P([0-9a-fA-F]+)$", sid)
            argv = starts.get(sid, [])
            if (name == "cat-file" and pid and int(pid[1], 16) == record["child_pid"]
                    and "cat-file" in argv and "--batch-check" in argv):
                classifiers[sid] = record
    fetches = {sid for sid, name in names.items() if name == "fetch"}
    excluded = []
    for sid in sorted(fetches):
        ancestors = [parent for parent in classifiers if sid.startswith(parent + "/")]
        if not ancestors or exits.get(sid, 0) == 0:
            continue
        # Requiring no child at all is conservative: it proves no upload-pack,
        # remote helper, ssh, or other transport was started by this fetch.
        if any(e["event"] == "child_start"
               and (e["sid"] == sid or e["sid"].startswith(sid + "/")) for e in events):
            continue
        parent = max(ancestors, key=len)
        excluded.append(dict(fetch_sid=sid, fetch_exit=exits[sid],
                             classifier_sid=parent,
                             classifier_exit=classifiers[parent]["status"]))
    return fetches - {e["fetch_sid"] for e in excluded}, excluded


class Run:
    def __init__(self, jj, git, output):
        self.jj, self.git, self.output = jj, git, output
        output.mkdir(parents=True, exist_ok=False)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("GIT_", "JJ_", "PC_"))
                    and k not in ("SSH_ASKPASS", "SSH_AUTH_SOCK")}
        home = output / "home"
        home.mkdir()
        self.env.update(HOME=str(home), XDG_CONFIG_HOME=str(home),
                        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                        GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="Fixture",
                        GIT_COMMITTER_NAME="Fixture", GIT_AUTHOR_EMAIL="fixture@example.invalid",
                        GIT_COMMITTER_EMAIL="fixture@example.invalid",
                        GIT_AUTHOR_DATE="2001-01-01T00:00:00Z",
                        GIT_COMMITTER_DATE="2001-01-01T00:00:00Z",
                        JJ_USER="Fixture", JJ_EMAIL="fixture@example.invalid",
                        JJ_TIMESTAMP="2001-01-01T00:00:00Z", JJ_OP_TIMESTAMP="2001-01-01T00:00:00Z",
                        JJ_OP_HOSTNAME="fixture.invalid", JJ_OP_USERNAME="fixture", JJ_RANDOMNESS_SEED="0",
                        JJ_CONFIG=os.devnull, LC_ALL="C", PC_REAL_GIT=git,
                        PC_SHIM_LOG=str(output / "setup.shim"))
        self.counter = 0
        self.shim = output / "git-shim"
        self.shim.write_text(f"#!{sys.executable}\n" + SHIM)
        self.shim.chmod(0o755)
        identities = {}
        for name, exe in (("git", git), ("jj", jj)):
            identities[name] = dict(path=exe, sha256=sha256_file(exe),
                                    version=self.cmd(output, exe, "--version").stdout.decode())
        write_json(output / "executables.json", identities)

    def cmd(self, cwd, *argv, data=None, env=None, ok=True, timeout=60):
        self.counter += 1
        stem = self.output / f"command-{self.counter:05}"
        command = list(map(str, argv))
        started = time.monotonic()
        child = subprocess.Popen(command, cwd=cwd, env=self.env | (env or {}),
                                 stdin=subprocess.PIPE if data is not None else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        timed_out = False
        try:
            stdout, stderr = child.communicate(data, timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGKILL)
            stdout, stderr = child.communicate()
        Path(str(stem) + ".stdout").write_bytes(stdout)
        Path(str(stem) + ".stderr").write_bytes(stderr)
        write_json(Path(str(stem) + ".json"), dict(command=command, cwd=str(cwd),
                   stdin_base64=base64.b64encode(data or b"").decode(),
                   environment=env or {}, status=child.returncode, timeout=timed_out,
                   seconds=time.monotonic() - started))
        require(not timed_out, f"command exceeded {timeout}s: {command}; evidence {stem}")
        require(not ok or child.returncode == 0,
                f"exit {child.returncode}: {command}; evidence {stem}\n{stderr.decode(errors='replace')}")
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)

    def g(self, cwd, *args, **kwargs):
        return self.cmd(cwd, self.git, *args, **kwargs)

    def j(self, cwd, *args, **kwargs):
        # Same logical command in full/partial clones gets the same randomness,
        # without giving every new commit the same change ID. Initialization
        # also takes its repository: jj derives each repository's secure config
        # ID from it, and two repositories sharing HOME must not share one.
        seed_parts = list(map(str, args))
        if tuple(seed_parts[:2]) == ("git", "init"):
            # Relative to the output root, so runs stay reproducible across roots.
            seed_parts.append(Path(cwd).resolve().relative_to(self.output.resolve()).as_posix())
        seed = int.from_bytes(hashlib.sha256("\0".join(seed_parts).encode()).digest()[:8], "little") >> 1
        env = {"JJ_RANDOMNESS_SEED": str(seed)} | kwargs.pop("env", {})
        return self.cmd(cwd, self.jj, "--config", 'ui.color="never"',
                        "--config", 'ui.paginate="never"', "--config",
                        "git.executable-path=" + json.dumps(str(self.shim)), *args, env=env, **kwargs)

    def oid(self, cwd, revision):
        return self.g(cwd, "rev-parse", revision).stdout.decode().strip()

    def jid(self, cwd, revision="@"):
        return self.j(cwd, "log", "--no-graph", "-r", revision,
                      "-T", "commit_id").stdout.decode().strip()

    def tree(self, cwd, revision):
        return parse_tree(self.g(cwd, "ls-tree", "-rz", "--full-tree", revision,
                                 env={"GIT_NO_LAZY_FETCH": "1"}).stdout)

    def inventory(self, cwd, label, required=()):
        raw = self.g(cwd, "rev-list", "--objects", "--missing=print", "--all",
                     env={"GIT_NO_LAZY_FETCH": "1"}).stdout
        present, absent = parse_inventory(raw)
        ids = sorted(set(required))
        # rev-list cannot enumerate children of a missing tree. Check every exact
        # required ID independently, using a no-lazy batch header lookup.
        rows = self.g(cwd, "cat-file", "--batch-check", data="".join(i + "\n" for i in ids).encode(),
                      env={"GIT_NO_LAZY_FETCH": "1"}).stdout.splitlines()
        require(len(rows) == len(ids), "non-hydrating inventory returned incomplete output")
        exact = {}
        for oid, row in zip(ids, rows):
            require(row.startswith(oid.encode() + b" "), f"unordered object inventory {row!r}")
            exact[oid] = row.decode()
            require(row.endswith(b" missing"), f"warm required object {oid}: {row!r}")
        write_json(self.output / (label + ".inventory.json"),
                   dict(present=sorted(present), missing=sorted(absent), exact=exact))

    def hydrate(self, cwd, ids):
        ids = sorted(set(ids))
        if ids:
            self.g(cwd, "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin",
                   *FETCH_OPTIONS, data="".join(i + "\n" for i in ids).encode())

    def trace(self, cwd, label, *args, mode="forward", ok=True, extra_env=None):
        log = self.output / (label + ".shim")
        trace = self.output / (label + ".trace2.jsonl")
        result = self.j(cwd, *args, ok=ok,
                        env={"PC_SHIM_LOG": str(log), "PC_SHIM_MODE": mode,
                             "GIT_TRACE2_EVENT": str(trace)} | (extra_env or {}))
        records = [json.loads(p.read_text()) for p in log.glob("*.json")] if log.exists() else []
        records.sort(key=lambda x: x["started"])
        events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        # Each trace SID identifies one real process. child_start is retained
        # separately, not added again to cmd_name; maintenance is not retrieval.
        fetches, excluded = retrieval_processes(events, records)
        roots = {sid for sid in fetches if "/" not in sid}
        nested = fetches - roots
        direct = [r for r in records if r["retrieval"]]
        require(len(roots) <= len(direct), "an object fetch bypassed the configured Git executable")
        accounting = dict(direct=direct, nested=sorted(nested),
                          retrieval_count=len(direct) + len(nested),
                          excluded_classifier_fetches=excluded,
                          child_events=[e for e in events if e["event"] in ("child_start", "child_exit")])
        write_json(self.output / (label + ".accounting.json"), accounting)
        return result, accounting, records


class Fixture:
    def __init__(self, run, merge=False, virtual=False):
        self.r = run
        self.source = run.output / ("merge-source" if merge else "source")
        self.source.mkdir()
        run.g(self.source, "init", "-b", "E")
        run.g(self.source, "config", "uploadpack.allowFilter", "true")
        run.g(self.source, "config", "receive.denyCurrentBranch", "ignore")
        self.commits = {}
        self.contents = {}
        self.commit("E", {}, [])
        if virtual:
            self.make_virtual()
        elif merge:
            self.make_merge()
        else:
            self.make_main()
        self.maps = {ref: run.tree(self.source, oid) for ref, oid in self.commits.items()}
        write_json(run.output / "source.json", dict(commits=self.commits, maps=self.maps))

    def commit(self, name, files, parents):
        r = self.r
        # A private temporary index lets all branches share E as the empty HEAD.
        index = self.source / ("index-" + name)
        env = {"GIT_INDEX_FILE": str(index)}
        r.g(self.source, "read-tree", "--empty", env=env)
        entries = []
        for path, (mode, content) in sorted(files.items()):
            oid = blob_id(content)
            if oid not in self.contents:
                actual = r.g(self.source, "hash-object", "-w", "--stdin", data=content).stdout.strip().decode()
                require(actual == oid, "Git and fixture blob hashes disagree")
                self.contents[oid] = content
            entries.append(f"{mode} {oid}\t{path}\0".encode())
        r.g(self.source, "update-index", "-z", "--index-info", data=b"".join(entries), env=env)
        tree = r.g(self.source, "write-tree", env=env).stdout.strip().decode()
        args = ["commit-tree", tree, "-m", name]
        for parent in parents:
            args += ["-p", self.commits[parent]]
        oid = r.g(self.source, *args).stdout.strip().decode()
        r.g(self.source, "update-ref", "refs/heads/" + name, oid)
        self.commits[name] = oid
        return oid

    def make_main(self):
        # f plus 1499 regular files. Rename replaces a path, not a counted file.
        b = {"f": ("100644", b"base first\nkeep 1\nkeep 2\nbase last\n")}
        for i in range(1499):
            directory = ("a", "b", "excluded")[i % 3]
            path = f"{directory}/file-{i:04}"
            if i == 0:
                path = "a/space café"
            data = b"".join(f"file {i:04} line {line:02}\n".encode() for line in range(20))
            b[path] = ("100755" if i == 1 else "100644", data)
        b["link"] = ("120000", "a/space café".encode("utf-8"))
        self.files = b
        self.commit("B", b, ["E"])
        x = b.copy()
        x["f"] = ("100644", b"X first\nkeep 1\nkeep 2\nbase last\n")
        old = x.pop("a/space café")
        x["a/renamed café"] = (old[0], old[1].replace(b"line 10", b"edit 10"))
        for i in range(500):
            x[f"{('a', 'b', 'excluded')[i % 3]}/added-{i:04}"] = (
                "100755" if i == 0 else "100644", f"new distinct file {i:04}\n".encode())
        self.commit("X", x, ["B"])
        y = b.copy()
        y["f"] = ("100644", b"base first\nkeep 1\nkeep 2\nY last\n")
        for i in range(100, 200):
            del y[f"{('a', 'b', 'excluded')[i % 3]}/file-{i:04}"]
        self.commit("Y", y, ["B"])
        z = b.copy()
        z["f"] = ("100644", b"Z first\nkeep 1\nkeep 2\nbase last\n")
        self.commit("Z", z, ["B"])
        require(len([v for v in x.values() if v[0].startswith("100")]) == 2000,
                "fixture X must contain exactly 2000 regular files")
        require(len({blob_id(v[1]) for v in x.values() if v[0].startswith("100")}) == 2000,
                "fixture X must have 2000 distinct regular-file IDs")

    def make_merge(self):
        b, x, y = {}, {}, {}
        self.groups = {"a": set(), "b": set()}
        for directory in self.groups:
            for i in range(16):
                path = f"{directory}/merge-{i:02}"
                base = f"{directory}/{i} first\nkeep one\nkeep two\n{directory}/{i} last\n".encode()
                sides = [base, base.replace(b" first", b" X first"), base.replace(b" last", b" Y last")]
                for files, data in zip((b, x, y), sides):
                    files[path] = ("100644", data)
                    self.groups[directory].add(blob_id(data))
        for files in (b, x, y):
            files["unrelated/untouched"] = ("100644", b"must remain cold untouched\n")
            files["unrelated/trivial"] = ("100644", b"trivial base\n")
        x["unrelated/trivial"] = y["unrelated/trivial"] = ("100644", b"trivially same\n")
        x["unrelated/one-sided"] = ("100644", b"one sided cold\n")
        self.commit("B", b, ["E"])
        self.commit("X", x, ["B"])
        self.commit("Y", y, ["B"])
        self.eligible = self.groups["a"] | self.groups["b"]
        self.unrelated = {blob_id(data) for files in (b, x, y)
                          for path, (_, data) in files.items() if path.startswith("unrelated/")}
        require(len(self.eligible) == 96, "32 two-sided files must have 96 distinct eligible IDs")
        write_json(self.r.output / "merge-inputs.json",
                   dict(groups={k: sorted(v) for k, v in self.groups.items()},
                        eligible=sorted(self.eligible), unrelated=sorted(self.unrelated)))

    def make_virtual(self):
        # File/delete merge bases stay unresolved without reading their blobs.
        # Both resolved parents then require a VB/M at all four paths. Thus the
        # override/with_virtual_bases loops, not an earlier content merge, see
        # the first cold frontier. Different paths have different OIDs.
        paths = [f"v/file-{i}" for i in range(4)]
        b = {p: ("100644", (p + " base\n").encode()) for p in paths}
        b["unrelated/untouched"] = ("100644", b"virtual unrelated stays cold\n")
        a = b | {p: ("100644", (p + " left base\n").encode()) for p in paths}
        c = {"unrelated/untouched": b["unrelated/untouched"]}
        third = b | {p: ("100644", (p + " third base\n").encode()) for p in paths}
        x = b | {p: ("100644", (p + " resolved X\n").encode()) for p in paths}
        y = b | {p: ("100644", (p + " resolved Y\n").encode()) for p in paths}
        m = b | {p: ("100644", (p + " three-parent resolution\n").encode()) for p in paths}
        d = b | {p: ("100644", (p + " descendant destination\n").encode()) for p in paths}
        n = b | {p: ("100644", (p + " rebase source N\n").encode()) for p in paths}
        for name, files, parents in [
            ("B", b, ["E"]), ("A", a, ["B"]), ("C", c, ["B"]), ("T", third, ["B"]),
            ("X", x, ["A", "C"]), ("Y", y, ["C", "A"]),
            ("M", m, ["A", "C", "T"]), ("D", d, ["M"]), ("N", n, ["B"]),
        ]:
            self.commit(name, files, parents)
        ids = lambda files: {blob_id(files[p][1]) for p in paths}
        self.virtual_frontiers = {"fold": ids(x) | ids(y), "rewrite": ids(m) | ids(d),
                                  "rule": ids(x) | ids(y)}
        self.virtual_rule_setup = ids(b) | ids(n)
        self.virtual_unrelated = {blob_id(b["unrelated/untouched"][1])}
        self.virtual_paths = paths
        write_json(self.r.output / "virtual-frontiers.json",
                   {name: sorted(frontier) for name, frontier in self.virtual_frontiers.items()})

    def add_virtual_commits(self):
        r = self.r
        scratch = r.output / "virtual-builder"
        r.g(r.output, "clone", "--no-checkout", self.source.as_uri(), scratch)
        r.j(scratch, "git", "init", "--colocate")
        self.virtual = {}
        # The unused B files keep CW's terms promised without using f/X's edits.
        values = [v[1] for p, v in sorted(self.files.items()) if p.endswith(("0200", "0201", "0202"))]
        require(len(values) == 3, "missing B term carriers")
        for label in ("V", "W"):
            base, left, right = values
            if label == "V":
                right = b"excluded virtual term never sent to source\n"
            ids = []
            for parents, text in [(["B@origin"], base), (None, left)]:
                if parents:
                    r.j(scratch, "new", *parents, "-m", label + " scratch base")
                else:
                    r.j(scratch, "new", ids[0], "-m", label + " scratch left")
                (scratch / "f").write_bytes(text)
                ids.append(r.jid(scratch))
            r.j(scratch, "new", ids[0], "-m", label + " scratch right")
            (scratch / "f").write_bytes(right)
            right_id = r.jid(scratch)
            sides = []
            for order, text in [([ids[1], right_id], b"final left differs\n"),
                                ([right_id, ids[1]], b"final right differs\n")]:
                r.j(scratch, "new", *order, "-m", label + " resolved side")
                (scratch / "f").write_bytes(text)
                sides.append(r.jid(scratch))
            r.j(scratch, "new", *sides, "-m", label + " merge")
            merge_id = r.jid(scratch)
            # Copy only the conflicted tree onto B, never its criss-cross history.
            r.j(scratch, "new", "B@origin", "-m", "C" + label)
            r.j(scratch, "restore", "--from", merge_id)
            cv = r.jid(scratch)
            r.j(scratch, "bookmark", "set", "C" + label, "-r", cv)
            entries = r.tree(scratch, cv)
            base_entries = [(p, oid) for p, (_, kind, oid) in entries.items()
                            if kind == "blob" and ".jjconflict-base-" in p and p.endswith("/f")]
            require(base_entries, "merge did not store a conflict base at f")
            markers = []
            for path, oid in base_entries:
                content = r.g(scratch, "cat-file", "blob", oid).stdout
                terms = marker_terms(content)
                if terms:
                    markers.append((oid, terms))
            require(len(markers) == 1, "merge must create one valid VB/M base")
            marker, terms = markers[0]
            absent = blob_id(right) if label == "V" else None
            require((absent in terms) if absent else all(t in self.contents for t in terms),
                    "VB/M names unexpected terms")
            r.j(scratch, "new", cv, "-m", "D" + label)
            (scratch / "f").write_bytes(("resolution D" + label + "\n").encode())
            dv = r.jid(scratch)
            r.j(scratch, "bookmark", "set", "D" + label, "-r", dv)
            self.commits["C" + label], self.commits["D" + label] = cv, dv
            self.virtual[label] = dict(marker=marker, terms=terms, absent=absent)
        r.j(scratch, "git", "push", "--allow-conflicts", "--bookmark", "CV",
            "--bookmark", "DV", "--bookmark", "CW", "--bookmark", "DW")
        reachable, _ = parse_inventory(r.g(self.source, "rev-list", "--objects", "--all").stdout)
        for label, info in self.virtual.items():
            for term in info["terms"]:
                if term == info["absent"]:
                    result = r.g(self.source, "cat-file", "-e", term, ok=False,
                                 env={"GIT_NO_LAZY_FETCH": "1"})
                    require(result.returncode != 0, "CV absent term leaked into source")
                else:
                    require(term in reachable, f"{label} term {term} is not reachable at source")
        self.maps = {ref: r.tree(self.source, oid) for ref, oid in self.commits.items()}
        write_json(r.output / "virtual-source.json", dict(commits=self.commits, virtual=self.virtual,
                                                         maps=self.maps))


def marker_terms(content):
    """Verify jj-written VB/M hashes before trusting their named OIDs.

    This is the format in virtual_base.rs, shared with vb-chain.py. It does not
    plant or repair the marker: CV/CW must be produced by jj's merge.
    """
    lines = content.splitlines(keepends=True)
    opens = []
    for i, line in enumerate(lines):
        match = re.fullmatch(rb"<<<<<<< jj virtual merge base ([0-9a-f]{32}) ([0-9]+) (.+)\n", line)
        if match:
            opens.append((i, match))
    if not opens:
        return []
    salt = max(int(m[2]) for _, m in opens)
    selected = [(i, m) for i, m in opens if int(m[2]) == salt]
    previous = 0
    names = None
    terms = []
    for ordinal, (start, match) in enumerate(selected):
        token, _, tail = match.groups()
        require(names is None or names == tail, "VB/M blocks disagree on terms")
        names = tail
        sides = [b""]
        end = start + 1
        while end < len(lines) and lines[end] != b">>>>>>> " + token + b"\n":
            if lines[end] == b"======= " + token + b"\n":
                sides.append(b"")
            else:
                sides[-1] += lines[end]
            end += 1
        require(end < len(lines), "VB/M block does not close")
        hasher = hashlib.blake2b()
        def hashed(data):
            hasher.update(struct.pack("<Q", len(data)))
            hasher.update(data)
        hashed(b"jj virtual merge base")
        hasher.update(struct.pack("<Q", ordinal))
        hashed(tail)
        hashed(b"".join(lines[previous:start]))
        hasher.update(struct.pack("<Q", len(sides)))
        for side in sides:
            hashed(side)
        hashed(b"".join(lines[end + 1:]) if ordinal == len(selected) - 1 else b"")
        hasher.update(struct.pack("<Q", salt))
        require(hasher.digest()[:16].hex().encode() == token, "invalid VB/M hash")
        previous = end + 1
        for term in re.findall(rb"file:([0-9a-f]{40})(?=[:@ ]|$)", tail):
            oid = term.decode()
            if oid not in terms:
                terms.append(oid)
    require(terms, "VB/M has no file terms")
    return terms


def clone(r, fixture, name, partial=True, filter_name="blob:none"):
    path = r.output / name
    options = ["--filter=" + filter_name] if partial else []
    r.g(r.output, "clone", *options, "--no-checkout", fixture.source.as_uri(), path)
    # E is the source's empty default. Init must not accidentally check out B.
    require(r.oid(path, "HEAD") == fixture.commits["E"], "default branch is not empty E")
    r.j(path, "git", "init", "--colocate")
    return path


def file_ids(fixture, ref):
    return {oid for mode, kind, oid in fixture.maps[ref].values() if kind == "blob"}


def rewritten(description, original):
    """Revset of the rewritten commit whose whole description is `description`.

    Git's commit-tree -m and jj's -m both end a description with a newline,
    which an exact match must include. `original` excludes the unrewritten
    fixture commit that carries the same description.
    """
    return "description(exact:" + json.dumps(description + "\n") + ") & ~" + original


def snapshot(path):
    result = {}
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".jj"))
        # os.walk puts directory symlinks in dirs; compare their targets too.
        links = [d for d in dirs if (Path(root) / d).is_symlink()]
        dirs[:] = [d for d in dirs if d not in links]
        for name in sorted(files + links):
            if name in (".git", ".jj"):
                continue
            p = Path(root) / name
            rel = str(p.relative_to(path))
            if p.is_symlink():
                result[rel] = ("120000", os.fsencode(os.readlink(p)))
            else:
                result[rel] = ("100755" if p.stat().st_mode & stat.S_IXUSR else "100644", p.read_bytes())
    return result


def compare_snapshots(r, full, partial, label):
    expected, actual = snapshot(full), snapshot(partial)
    write_json(r.output / (label + ".files.json"),
               {"expected": {p: [m, base64.b64encode(b).decode()] for p, (m, b) in expected.items()},
                "actual": {p: [m, base64.b64encode(b).decode()] for p, (m, b) in actual.items()}})
    require(expected == actual, f"{label}: file bytes, modes or symlink targets differ")


def compare_trees(r, full, partial, revision, label, sparse=False):
    # debug tree includes each conflict term, mode and ID; no generated commit
    # metadata is compared and no file content or conflict is normalized away.
    a = r.j(full, "debug", "tree", "-r", revision).stdout
    b = r.j(partial, "debug", "tree", "-r", revision).stdout
    (r.output / (label + ".full-tree")).write_bytes(a)
    (r.output / (label + ".partial-tree")).write_bytes(b)
    require(a == b, f"{label}: exact tree entries/conflict terms differ")
    full_entries = r.tree(full, r.jid(full, revision))
    partial_entries = r.tree(partial, r.jid(partial, revision))
    require(full_entries == partial_entries, f"{label}: stored modes/OIDs/conflict terms differ")
    compared = {}
    for path, (mode, kind, oid) in full_entries.items():
        logical_path = path.split("/", 1)[1] if path.startswith(".jjconflict-") else path
        selected = logical_path.startswith(("a/", "b/")) if sparse else (
            logical_path == "f" or logical_path.startswith("v/")
            or re.fullmatch(r"[ab]/merge-[0-9]+", logical_path))
        if kind == "blob" and selected:
            expected = r.g(full, "cat-file", "blob", oid).stdout
            actual = r.g(partial, "cat-file", "blob", oid, env={"GIT_NO_LAZY_FETCH": "1"}).stdout
            require(expected == actual, f"{label}: actual term bytes differ at {path}")
            compared[path] = [mode, oid, base64.b64encode(actual).decode()]
    write_json(r.output / (label + ".term-bytes.json"), compared)
    return a


def fetched_ids(accounting):
    result = []
    for record in accounting["direct"]:
        raw = base64.b64decode(record["stdin_base64"])
        ids = raw.splitlines()
        require(all(OID.fullmatch(i) for i in ids), "retrieval stdin contains a non-OID")
        result.append([i.decode() for i in ids])
    return result


def assert_batches(accounting, groups):
    sets = fetched_ids(accounting)
    require(accounting["retrieval_count"] == len(groups),
            f"expected {len(groups)} retrievals, got {accounting['retrieval_count']}")
    require(len(sets) == len(groups), "expected configured-executable batches, not lazy per-object reads")
    for ids in sets:
        require(len(ids) == len(set(ids)), "duplicate OIDs in retrieval stdin")
    require(sorted(map(sorted, sets)) == sorted(map(sorted, groups)), "wrong exact batch OID sets")


def assert_context(result, ids, git_error=False, permission=False):
    require(result.returncode != 0, "unrecovered read unexpectedly succeeded")
    text = result.stderr.lower()
    require(any(oid.encode() in text for oid in ids), "failure omitted the required object's ID")
    require(any(word in text for word in (b"file", b"blob", b"object", b"tree")),
            "failure omitted object/type context")
    if git_error:
        require(b"fatal:" in text or b"fixture fixed stderr" in text or b"fixture refuses" in text,
                "failed retrieval lost Git stderr")
    if permission:
        require(b"permission" in text or b"access is denied" in text, "failure lost permission context")


def virtual_paths_case(r, case):
    f = Fixture(r, virtual=True)
    full = clone(r, f, "full", partial=False)
    partial = clone(r, f, "partial")
    fold = case == "B-fold-virtual-paths"
    rule = case == "B-rule-overrides-virtual-paths"
    frontier = f.virtual_frontiers["rule" if rule else "fold" if fold else "rewrite"]
    if rule:
        # Rebase's merge_parents explicitly requests resolve=false. Its new
        # two-parent base therefore cannot use FoldedMerge::merge_next.
        r.hydrate(partial, f.virtual_rule_setup)
    r.inventory(partial, "known-frontier-before", frontier)
    r.inventory(partial, "unrelated-before", f.virtual_unrelated)
    if fold:
        args = ["new", "--no-edit", "X@origin", "Y@origin"]
        revision = "children(X@origin) & children(Y@origin)"
    elif rule:
        args = ["rebase", "--ignore-immutable", "-r", "N@origin", "-d", "X@origin", "-d", "Y@origin"]
        revision = rewritten("N", "N@origin")
    else:
        args = ["squash", "--ignore-immutable", "--from", "M@origin", "--into", "D@origin", "-u"]
        revision = rewritten("D", "D@origin")
    expected = r.j(full, *args)
    actual, accounting, _ = r.trace(partial, "driven", *args, ok=False)
    require(actual.returncode == expected.returncode, "multi-path virtual merge exit differs")
    compare_trees(r, full, partial, revision, case)
    assert_batches(accounting, [frontier])
    r.inventory(partial, "unrelated-after", f.virtual_unrelated)
    if fold:
        stored = r.tree(partial, r.jid(partial, revision))
        markers = {}
        for path, (_, kind, oid) in stored.items():
            if (kind == "blob" and path.startswith(".jjconflict-base-")
                    and path.split("/", 1)[1] in f.virtual_paths):
                content = r.g(partial, "cat-file", "blob", oid, env={"GIT_NO_LAZY_FETCH": "1"}).stdout
                terms = marker_terms(content)
                if terms:
                    markers[path] = sorted(terms)
        write_json(r.output / "multi-path-markers.json", markers)
        require(len(markers) == len(f.virtual_paths),
                "multi-path fold fixture did not create a VB/M at every path")


def ordinary_case(r, case):
    merge = case in ("B-fold", "B-tree-merger")
    f = Fixture(r, merge=merge)
    full = clone(r, f, "full", partial=False)
    partial = clone(r, f, "partial", filter_name="tree:0" if case == "F-tree-cold" else "blob:none")
    commands = {
        "F-new": ["new", "X@origin"], "B-checkout": ["new", "X@origin"],
        "F-edit": ["edit", "--ignore-immutable", "X@origin"],
        "F-merge-clean": ["new", "X@origin", "Y@origin"],
        "F-merge-conflict": ["new", "X@origin", "Z@origin"],
        "F-rebase": ["rebase", "--ignore-immutable", "-r", "X@origin", "-d", "Y@origin"],
        "F-similarity": ["diff", "-r", "X@origin", "--git"],
        "F-file-show": ["file", "show", "-r", "B@origin", "f"],
        "F-tree-cold": ["new", "X@origin"],
        "B-fold": ["new", "--no-edit", "X@origin", "Y@origin"],
        "B-tree-merger": ["rebase", "--ignore-immutable", "-r", "X@origin", "-d", "Y@origin"],
        "S-sparse": ["new", "X@origin"],
        "F-update-stale": ["workspace", "update-stale"],
    }
    args = commands[case]
    revision = "@"
    required = file_ids(f, "X")
    if case in ("F-rebase", "B-tree-merger"):
        revision = rewritten("X", "X@origin")
    if case == "B-fold":
        revision = "children(X@origin) & children(Y@origin)"
    if case == "F-file-show":
        required = {f.maps["B"]["f"][2]}
    if case == "F-similarity":
        required = {f.maps["B"]["a/space café"][2], f.maps["X"]["a/renamed café"][2]}
    if case in ("F-merge-clean", "F-merge-conflict", "F-rebase"):
        required |= file_ids(f, "B") | file_ids(f, "Y" if case != "F-merge-conflict" else "Z")
    if merge:
        required = f.eligible
    excluded = set()
    if case == "S-sparse":
        for path in (full, partial):
            r.j(path, "sparse", "set", "--clear", "--add", "a", "--add", "b")
        required = {oid for path, (_, kind, oid) in f.maps["X"].items()
                    if kind == "blob" and path.startswith(("a/", "b/"))}
        excluded = file_ids(f, "X") - required
    if case == "F-update-stale":
        required = file_ids(f, "X") - file_ids(f, "B")
        paths = []
        for path in (full, partial):
            if path == partial:
                r.hydrate(path, file_ids(f, "B"))
            r.j(path, "new", "B@origin")
            second = r.output / (path.name + "-second")
            r.j(path, "workspace", "add", "--name", "second", "-r", "B@origin", second)
            commit = r.jid(second)
            r.j(path, "--ignore-working-copy", "rebase", "--ignore-immutable", "-r", commit,
                "-d", "X@origin")
            paths.append(second)
        full, partial = paths
    inventory_path = r.output / "partial"  # second workspace shares this Git ODB
    r.inventory(inventory_path, "before", required)
    if case == "F-tree-cold":
        r.inventory(inventory_path, "cold-X-tree", {r.oid(f.source, "X^{tree}")})
    if excluded:
        r.inventory(inventory_path, "excluded-before", excluded)
    if merge:
        r.inventory(inventory_path, "unrelated-before", f.unrelated)
    expected = r.j(full, *args)
    actual, accounting, _ = r.trace(partial, "driven", *args, ok=False)
    require(actual.returncode == expected.returncode,
            f"{case}: partial exit {actual.returncode} != full exit {expected.returncode}; see driven evidence")
    if case in ("F-file-show", "F-similarity"):
        require(actual.stdout == expected.stdout and actual.stdout, f"{case}: output bytes differ or are empty")
        if case == "F-similarity":
            require(b"rename from a/space" in actual.stdout and b"rename to a/renamed" in actual.stdout,
                    "similarity rename-with-edit was not detected")
        else:
            require(actual.stdout == f.contents[next(iter(required))], "file-show returned fabricated bytes")
            assert_batches(accounting, [required])
        return
    if case not in ("B-fold", "B-tree-merger", "F-rebase"):
        compare_snapshots(r, full, partial, case)
    tree = compare_trees(r, full, partial, revision, case, sparse=case == "S-sparse")
    if case == "F-merge-conflict":
        require(b"Conflict" in tree and snapshot(partial)["f"][1], "conflicting merge silently resolved or empty")
    if case == "F-tree-cold":
        require(b"warning" not in actual.stderr.lower(), "cold tree checkout emitted an index-reset warning")
        write_json(r.output / "tree-versus-blob-fetches.json",
                   [{"ids": ids, "trees": [i for i in ids if i not in file_ids(f, "X")]} for ids in fetched_ids(accounting)])
    if case == "B-checkout":
        regular = {oid for mode, _, oid in f.maps["X"].values() if mode.startswith("100")}
        require(len(regular) >= 2000 and regular <= required, "checkout lost required distinct regular blobs")
        assert_batches(accounting, [required])
    if merge:
        assert_batches(accounting, [f.eligible] if case == "B-fold" else list(f.groups.values()))
        r.inventory(inventory_path, "unrelated-after", f.unrelated)
    if excluded:
        r.inventory(inventory_path, "excluded-after", excluded)


def refs_and_fetch_head(r, path):
    gitdir = Path(r.g(path, "rev-parse", "--absolute-git-dir").stdout.decode().strip())
    head = gitdir / "FETCH_HEAD"
    # Include tags and Git's submodule config in isolation comparisons.
    return dict(refs=r.g(path, "for-each-ref", "--format=%(refname) %(objectname)").stdout.hex(),
                fetch_head=head.read_bytes().hex() if head.exists() else None,
                config=r.g(path, "config", "--null", "--get-regexp", r"^submodule\.", ok=False).stdout.hex())


def setup_transport_sentinels(r, f, path):
    r.g(f.source, "tag", "transport-tag", "X")
    r.g(path, "update-ref", "refs/remotes/origin/do-not-prune", f.commits["B"])
    r.g(path, "config", "submodule.sentinel.url", "file:///fixture/submodule-must-not-run")
    r.g(path, "config", "submodule.sentinel.active", "true")
    gitdir = Path(r.g(path, "rev-parse", "--absolute-git-dir").stdout.decode().strip())
    (gitdir / "FETCH_HEAD").write_bytes(b"fixture FETCH_HEAD must not change\n")


def declarations_case(r):
    f = Fixture(r)
    oid = f.maps["B"]["f"][2]
    declarations = ("promisor", "filter", "extension", "false-promisor",
                    "duplicates-includes", "extension-last")
    for name in declarations:
        path = clone(r, f, "declaration-" + name)
        r.g(path, "config", "--unset-all", "remote.origin.promisor")
        r.g(path, "config", "--unset-all", "remote.origin.partialclonefilter")
        if name == "promisor":
            r.g(path, "config", "remote.origin.promisor", "yes")
        elif name == "filter":
            r.g(path, "config", "remote.origin.partialCloneFilter", "blob:none")
        elif name == "extension":
            r.g(path, "config", "extensions.partialClone", "origin")
        elif name == "false-promisor":
            r.g(path, "config", "remote.origin.promisor", "false")
        else:
            include = r.output / (name + ".config")
            include.write_text('[remote "first"]\n url = ' + (r.output / "absent").as_uri() +
                               '\n promisor = true\n[remote "origin"]\n promisor = true\n' +
                               '[remote "origin"]\n promisor = false\n')
            r.g(path, "config", "include.path", include)
            if name == "extension-last":
                r.g(path, "config", "extensions.partialClone", "first")
        config = parse_config(r.g(path, "config", "--null", "--list", "--includes").stdout)
        write_json(r.output / (name + ".effective-config.json"), config)
        control = r.output / (name + "-git-control")
        shutil.copytree(path, control, symlinks=True)
        r.inventory(path, name + "-before", {oid})
        trace = r.output / (name + "-git.trace2.jsonl")
        oracle = r.g(control, "cat-file", "--batch-check", data=(oid + "\n").encode(),
                     env={"GIT_TRACE2_EVENT": str(trace)}, ok=False)
        result, accounting, _ = r.trace(path, name, "file", "show", "-r", "B@origin", "f", ok=False)
        oracle_events = [json.loads(line) for line in trace.read_text().splitlines()]
        oracle_routes = [e["argv"][e["argv"].index("fetch") + 1] for e in oracle_events
                         if e["event"] == "child_start" and "fetch" in e.get("argv", [])]
        actual_routes = [rec["argv"][rec["argv"].index("fetch") + 1] for rec in accounting["direct"]]
        require(actual_routes == oracle_routes,
                f"{name}: jj routes/order {actual_routes} != Git {oracle_routes}")
        if name == "false-promisor":
            require(result.returncode != 0 and accounting["retrieval_count"] == 0,
                    "false promisor declaration enabled recovery")
        else:
            require(oracle.returncode == 0 and oracle.stdout.endswith(b" blob " + str(len(f.contents[oid])).encode() + b"\n"),
                    "Git declaration oracle did not retrieve expected object")
            require(result.returncode == 0 and result.stdout == f.contents[oid], name + " cold read failed")


def invalid_promisor_case(r):
    """An invalid remote.NAME.promisor value fails only a recovery, as in Git.

    Git reads the value as a boolean only when it needs its promisor remotes:
    git log exits 0 in a full and in a partial clone, and a lazy read of a
    missing blob fails, naming the key and the value. A jj that reads the
    declarations when it opens a repository fails the full clone's jj log. A jj
    that drops the invalid declaration reads the blob through the clone's
    filter declaration, or fails with a missing-object error.
    """
    f = Fixture(r)
    oid = f.maps["B"]["f"][2]
    full = clone(r, f, "full", partial=False)
    partial = clone(r, f, "partial")
    r.inventory(partial, "before", {oid})
    for path in (full, partial):
        r.g(path, "config", "remote.origin.promisor", "maybe")
        config = parse_config(r.g(path, "config", "--null", "--list").stdout)
        write_json(r.output / (path.name + ".effective-config.json"), config)
    # Git's own behavior is the oracle. The lazy read runs in a copy, so that a
    # Git that recovered the blob anyway could not warm the jj clone.
    control = r.output / "partial-git-control"
    shutil.copytree(partial, control, symlinks=True)
    oracle = r.g(control, "cat-file", "-p", oid, ok=False)
    require(oracle.returncode != 0 and b"remote.origin.promisor" in oracle.stderr
            and b"maybe" in oracle.stderr,
            "Git's lazy read did not fail with the invalid promisor value")
    log = ("log", "--no-graph", "-r", "::remote_bookmarks()", "-T", 'commit_id ++ " " ++ description')
    outputs = []
    for path in (full, partial):
        commits = r.g(path, "log", "--format=%H", "--remotes=origin").stdout.split()
        result, accounting, _ = r.trace(path, path.name + "-log", *log, ok=False)
        require(result.returncode == 0,
                f"{path.name}: jj log exited {result.returncode} with an invalid promisor value")
        require(accounting["retrieval_count"] == 0, f"{path.name}: jj log started a recovery")
        require(commits and all(commit in result.stdout for commit in commits),
                f"{path.name}: jj log omitted commits that git log printed")
        outputs.append(result.stdout)
    require(outputs[0] == outputs[1], "jj log output differs between the full and partial clones")
    result, accounting, _ = r.trace(full, "full-file-show", "file", "show", "-r", "B@origin", "f",
                                    ok=False)
    require(result.returncode == 0 and result.stdout == f.contents[oid],
            "full clone did not read a present blob with an invalid promisor value")
    require(accounting["retrieval_count"] == 0, "full-clone read of a present blob started a recovery")
    before = refs_and_fetch_head(r, partial)
    result, accounting, records = r.trace(partial, "driven", "file", "show", "-r", "B@origin", "f",
                                          ok=False)
    assert_context(result, {oid})
    require(b"remote.origin.promisor" in result.stderr and b"maybe" in result.stderr,
            "recovery failure lost the configuration error")
    require(b"not found" not in result.stderr.lower(),
            "invalid promisor value became a missing-object error")
    require(accounting["retrieval_count"] == 0
            and not any(record["retrieval"] or record["classification"] for record in records),
            "invalid promisor value started a Git retrieval or classification")
    require(refs_and_fetch_head(r, partial) == before,
            "failed recovery changed refs/FETCH_HEAD/submodule config")
    # Restore the clone's own value for the inventory, which fetches nothing
    # and so must not depend on how Git reads the invalid value.
    r.g(partial, "config", "remote.origin.promisor", "true")
    r.inventory(partial, "after", {oid})


def transport_case(r, case):
    f = Fixture(r)
    path = clone(r, f, "partial")
    oid = f.maps["B"]["f"][2]
    setup_transport_sentinels(r, f, path)
    if case == "G-shared":
        r.g(path, "remote", "rename", "origin", "shared")
        # Keep explicit B@origin for command selection after renaming transport.
        r.g(path, "update-ref", "refs/remotes/origin/B", f.commits["B"])
        r.g(path, "remote", "add", "origin", "https://github.invalid/unrelated/repository.git")
    else:
        r.g(path, "remote", "add", "first", r.output / "absent-first")
        r.g(path, "config", "remote.first.promisor", "true")
        r.g(path, "config", "extensions.partialClone", "origin")
    r.inventory(path, "before", {oid})
    before = refs_and_fetch_head(r, path)
    result, accounting, _ = r.trace(path, "driven", "file", "show", "-r", "B@origin", "f")
    require(result.stdout == f.contents[oid], "transport read returned different bytes")
    routes = [rec["argv"][rec["argv"].index("fetch") + 1] for rec in accounting["direct"]]
    require(routes == (["shared"] if case == "G-shared" else ["first", "origin"]),
            f"incorrect promisor routes/order: {routes}")
    require(refs_and_fetch_head(r, path) == before, "object retrieval changed refs/FETCH_HEAD/submodules")
    for record in accounting["direct"]:
        require(all(flag in record["argv"] for flag in FETCH_OPTIONS), "missing isolation fetch option")
        require("--prune" not in record["argv"], "object fetch prunes refs")
    if case == "G-fallback":
        # The first server exists but lacks this OID, not just an absent URL.
        empty = r.output / "first-empty"
        r.g(r.output, "init", "--bare", empty)
        r.g(empty, "config", "uploadpack.allowFilter", "true")
        second = clone(r, f, "partial-lacks")
        r.g(second, "remote", "add", "first", empty.as_uri())
        r.g(second, "config", "remote.first.promisor", "true")
        r.g(second, "config", "extensions.partialClone", "origin")
        r.inventory(second, "lacks-before", {oid})
        result, accounting, _ = r.trace(second, "lacks", "file", "show", "-r", "B@origin", "f")
        require(result.stdout == f.contents[oid], "fallback after unavailable OID failed")
        require([set(ids) for ids in fetched_ids(accounting)] == [{oid}, {oid}],
                "fallback did not request only remaining IDs")


@contextlib.contextmanager
def authenticated_source(r, source):
    """Loopback smart HTTP, deliberately no CGIHTTPRequestHandler or real secrets."""
    requests = []
    authorization = "Basic " + base64.b64encode(b"fixture:fixture-only").decode()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.serve()

        def do_POST(self):
            self.serve()

        def serve(self):
            authenticated = self.headers.get("Authorization") == authorization
            requests.append(dict(method=self.command, path=self.path, authenticated=authenticated))
            if not authenticated:
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="partial-clone-fixture"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            url = urllib.parse.urlsplit(self.path)
            data = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            env = r.env | dict(GIT_PROJECT_ROOT=str(source.parent), GIT_HTTP_EXPORT_ALL="1",
                               PATH_INFO=url.path, QUERY_STRING=url.query,
                               REQUEST_METHOD=self.command, CONTENT_TYPE=self.headers.get("Content-Type", ""),
                               CONTENT_LENGTH=str(len(data)), REMOTE_USER="fixture",
                               REMOTE_ADDR="127.0.0.1", SERVER_PROTOCOL="HTTP/1.1",
                               SERVER_NAME="127.0.0.1", SERVER_PORT=str(self.server.server_port))
            if self.headers.get("Git-Protocol"):
                env["HTTP_GIT_PROTOCOL"] = self.headers["Git-Protocol"]
            result = subprocess.run([r.git, "http-backend"], input=data, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30, check=False)
            headers, separator, body = result.stdout.partition(b"\r\n\r\n")
            require(separator, "git http-backend returned no CGI headers")
            parsed = [line.split(b":", 1) for line in headers.split(b"\r\n")]
            status_code = next((int(value.strip().split()[0]) for key, value in parsed
                                if key.lower() == b"status"), 200)
            self.send_response(status_code)
            for key, value in parsed:
                if key.lower() not in (b"status", b"content-length"):
                    self.send_header(key.decode(), value.strip().decode())
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/{source.name}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        write_json(r.output / "http-requests.json", requests)
        require(any(row["authenticated"] for row in requests), "HTTP source never authenticated real Git")


def isolation_case(r):
    f = Fixture(r)
    path = clone(r, f, "partial")
    oid = f.maps["B"]["f"][2]
    helper_log = r.output / "credential-helper.log"
    helper = r.output / "credential-helper"
    helper.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
                      f"p=Path({str(helper_log)!r})\n"
                      "with p.open('a') as f: f.write(sys.argv[1] + '\\n')\n"
                      "sys.stdin.read()\n"
                      "if sys.argv[1] == 'get': print('username=fixture\\npassword=fixture-only\\n')\n")
    helper.chmod(0o755)
    setup_transport_sentinels(r, f, path)
    r.g(path, "config", "--add", "remote.origin.fetch",
        "+" + oid + ":refs/fixture/exact-oid-must-not-move")
    with authenticated_source(r, f.source) as url:
        r.g(path, "remote", "set-url", "origin", "fixture-rewrite:source")
        r.g(path, "config", "url." + url + ".insteadOf", "fixture-rewrite:source")
        r.g(path, "config", "credential.helper", "!" + shlex.quote(str(helper)))
        r.inventory(path, "before", {oid})
        before = refs_and_fetch_head(r, path)
        result, accounting, _ = r.trace(path, "driven", "file", "show", "-r", "B@origin", "f")
        require(result.stdout == f.contents[oid], "authenticated configured-Git read differs")
        assert_batches(accounting, [{oid}])
        require(helper_log.exists() and "get\n" in helper_log.read_text(), "real Git did not call credential helper")
        require(refs_and_fetch_head(r, path) == before, "retrieval changed refs/FETCH_HEAD/submodule config")
        args = accounting["direct"][0]["argv"]
        require(all(flag in args for flag in FETCH_OPTIONS) and "--prune" not in args,
                "retrieval permits tags, submodule recursion, FETCH_HEAD writes or pruning")
    refuse = clone(r, f, "refusing")
    r.inventory(refuse, "refusing-before", {oid})
    result, accounting, _ = r.trace(refuse, "refusing", "file", "show", "-r", "B@origin", "f",
                                    mode="refuse", ok=False)
    assert_context(result, {oid}, git_error=True)
    require(accounting["direct"] and all(rec["status"] == 73 for rec in accounting["direct"]),
            "configured refusing Git executable was not exercised")
    early = clone(r, f, "early-refusing")
    r.inventory(early, "early-refusing-before", file_ids(f, "X"))
    result, accounting, _ = r.trace(early, "early-refusing", "new", "X@origin",
                                    mode="early-refuse", ok=False)
    assert_context(result, file_ids(f, "X"), git_error=True)
    require(accounting["direct"], "early configured-executable rejection was not exercised")
    classified = clone(r, f, "classifier-isolation")
    r.g(classified, "config", "--add", "remote.origin.fetch",
        "+" + oid + ":refs/fixture/classifier-must-not-move")
    r.inventory(classified, "classifier-before", {oid})
    before = refs_and_fetch_head(r, classified)
    result, _, records = r.trace(classified, "classifier", "file", "show", "-r", "B@origin", "f",
                                 mode="failed-batch", ok=False)
    assert_context(result, {oid}, git_error=True)
    require(not any(record["classification"] for record in records),
            "tree-derived f unexpectedly started classification")
    require(all(rec["refs_before"] == rec["refs_after"] for rec in records
                if rec["retrieval"]), "failed fetch changed a ref or FETCH_HEAD")
    after = refs_and_fetch_head(r, classified)
    write_json(r.output / "classifier-ref-state.json", dict(before=before, after=after))
    require(before == after, "Git classification changed refs or FETCH_HEAD")
    # Content-derived VB/M terms exercise local-only per-ID classification and
    # the one reduced-set direct retry after an unpromised ID is removed.
    content = Run(r.jj, r.git, r.output / "content-derived-isolation")
    virtual_case(content, "F-vb-unpromised", isolation=True)


def errors_case(r, case):
    require(case != "E-permission" or os.geteuid() != 0, "E-permission requires a non-root process")
    f = Fixture(r)
    path = clone(r, f, "partial", partial=case not in ("E-local-missing", "E-corrupt", "E-permission"))
    oid = f.maps["B"]["f"][2]
    args = ["file", "show", "-r", "B@origin", "f"]
    if case in ("E-no-progress", "E-unreachable"):
        r.inventory(path, "before", {oid})
        if case == "E-unreachable":
            r.g(path, "remote", "set-url", "origin", r.output / "absent")
        result, accounting, records = r.trace(path, "failed", *args,
                mode="no-progress" if case == "E-no-progress" else "forward", ok=False)
        assert_context(result, {oid}, git_error=case == "E-unreachable")
        if case == "E-no-progress":
            require(len(accounting["direct"]) == 1 and accounting["retrieval_count"] == 1,
                    "no-progress read retried object fetch")
            classifications = [record for record in records if record["classification"]]
            require(not classifications, "tree-derived f must not start content-derived classification")
            require(records[-1]["retrieval"], "no-progress read continued after its one retrieval")
        else:
            r.g(path, "remote", "set-url", "origin", f.source.as_uri())
            result, _, _ = r.trace(path, "restored", *args)
            require(result.stdout == f.contents[oid], "next invocation after transport restoration failed")
        return
    # Unpack once into an isolated loose-only ODB. Do not issue thousands of
    # cat-file subprocesses or remove packs belonging to any other fixture.
    loose_path = r.output / "loose"
    loose_path.mkdir()
    r.g(loose_path, "init", "-b", "E")
    pack = r.g(f.source, "pack-objects", "--all", "--stdout").stdout
    r.g(loose_path, "unpack-objects", data=pack)
    for name, commit in f.commits.items():
        r.g(loose_path, "update-ref", "refs/remotes/origin/" + name, commit)
    r.g(loose_path, "update-ref", "refs/heads/E", f.commits["E"])
    if case == "E-permission":
        r.g(loose_path, "remote", "add", "origin", f.source.as_uri())
        r.g(loose_path, "config", "remote.origin.promisor", "true")
    r.j(loose_path, "git", "init", "--colocate")
    loose = loose_path / ".git" / "objects" / oid[:2] / oid[2:]
    require(loose.is_file(), "referenced loose object fixture was not created")
    if case == "E-local-missing":
        loose.unlink()
        result, accounting, _ = r.trace(loose_path, "missing", *args, ok=False)
        assert_context(result, {oid})
        require(accounting["retrieval_count"] == 0, "non-promisor read attempted retrieval")
    elif case == "E-corrupt":
        # Git writes loose objects read-only. Make this owned scratch object
        # writable only for the corrupting write, then restore its mode.
        mode = stat.S_IMODE(loose.stat().st_mode)
        loose.chmod(mode | stat.S_IWUSR)
        try:
            loose.write_bytes(b"not a zlib object\n")
        finally:
            loose.chmod(mode)
        for label in ("corrupt-no-promisor", "corrupt-with-promisor"):
            if label == "corrupt-with-promisor":
                r.g(loose_path, "remote", "add", "origin", f.source.as_uri())
                r.g(loose_path, "config", "remote.origin.promisor", "true")
            result, accounting, _ = r.trace(loose_path, label, *args, ok=False)
            assert_context(result, {oid})
            require(accounting["retrieval_count"] == 0, "corrupt object triggered retrieval")
    else:
        for label, target in (("object", loose), ("object-directory", loose.parent)):
            mode = target.stat().st_mode
            try:
                target.chmod(0)
                result, accounting, _ = r.trace(loose_path, label, *args, ok=False)
                assert_context(result, {oid}, permission=True)
                require(accounting["retrieval_count"] == 0, "permission failure triggered retrieval")
            finally:
                target.chmod(stat.S_IMODE(mode))


def virtual_case(r, case, mode="forward", isolation=False):
    f = Fixture(r)
    f.add_virtual_commits()
    label = "W" if case in ("E-vb-promised", "E-vb-promised-no-lazy-fetch") else "V"
    info = f.virtual[label]
    args = ["rebase", "--ignore-immutable", "-r", "D" + label + "@origin", "-d", "X@origin"]
    full = clone(r, f, "full", partial=False)
    expected = r.j(full, *args, ok=False)
    require(expected.returncode == 0, "full-clone virtual-base reference failed")
    partial = clone(r, f, "partial")
    terms = set(info["terms"])
    inherited = {"GIT_NO_LAZY_FETCH": "1"} if case == "E-vb-promised-no-lazy-fetch" else {}
    def configure_isolation(path):
        for oid in sorted(terms):
            r.g(path, "config", "--add", "remote.origin.fetch",
                "+" + oid + ":refs/fixture/content-" + oid)

    def assert_isolation(records, expected_order):
        classifications = [record for record in records if record["classification"]]
        require(classifications, "content-derived recognition did not start classification")
        require(all(record["allow_protocol"] == "" for record in classifications),
                "content-derived classification allowed a transport")
        require(all(record["no_lazy_fetch"] == "0" for record in classifications),
                "classification did not explicitly enable its local promised-object check")
        classified = []
        for record in classifications:
            ids = base64.b64decode(record["stdin_base64"]).splitlines()
            require(len(ids) == 1 and OID.fullmatch(ids[0]), "classifier was not one process per ID")
            classified.append(ids[0].decode())
        require(classified == expected_order, "classification violated holds_terms order or continued after not-promised")
        require(all(record["refs_before"] == record["refs_after"] for record in records
                    if record["retrieval"] or record["classification"]),
                "direct/reduced-set fetch or classifier changed refs/FETCH_HEAD")

    if isolation:
        configure_isolation(partial)
    if label == "W":
        # Trees are already local in blob:none. Hydrate every source blob except
        # the named terms, never the marker's textual hashes by accident.
        all_ids = set().union(*(file_ids(f, ref) for ref in f.maps))
        r.hydrate(partial, all_ids - terms)
        r.g(partial, "remote", "set-url", "origin", r.output / "absent")
        r.inventory(partial, "before", terms)
    else:
        required = {oid for ref in ("B", "X", "CV", "DV")
                    for path, (_, kind, oid) in f.maps[ref].items()
                    if kind == "blob" and (path == "f" or path.endswith("/f"))}
        r.inventory(partial, "before", required)
        r.inventory(partial, "named-terms-before", terms)
    result, accounting, records = r.trace(partial, "driven", *args, mode=mode, ok=False, extra_env=inherited)
    requested = set().union(*(set(ids) for ids in fetched_ids(accounting)))
    require(bool(requested & terms) if label == "W" else info["absent"] in requested,
            "virtual-base recognition path was not reached: no named term in shim stdin")
    if isolation:
        absent_index = info["terms"].index(info["absent"])
        assert_isolation(records, info["terms"][:absent_index + 1])
        batches = list(map(set, fetched_ids(accounting)))
        mixed = [(index, batch) for index, batch in enumerate(batches)
                 if info["absent"] in batch and len(batch) > 1]
        require(mixed, "content-derived case did not exercise a refused mixed batch")
        _, batch = mixed[0]
        require(batch == terms, "mixed batch did not contain the complete known VB/M frontier")
    if label == "W":
        assert_context(result, terms, git_error=True)
        if inherited:
            classifiers = [record for record in records if record["classification"]]
            require(classifiers and all(record["no_lazy_fetch"] == "0" for record in classifiers),
                    "inherited GIT_NO_LAZY_FETCH=1 hid a promised term from classification")
            require(all(record["allow_protocol"] == "" for record in classifiers),
                    "promised-term classification allowed a transport")
        r.g(partial, "remote", "set-url", "origin", f.source.as_uri())
        result, _, _ = r.trace(partial, "restored", *args, mode=mode, extra_env=inherited)
    require(result.returncode == expected.returncode, "virtual-base exit differs from full clone")
    revision = rewritten("D" + label, "D" + label + "@origin")
    compare_trees(r, full, partial, revision, "virtual-result")
    if label == "V":
        # Repeat with all readable objects present, no responding transport.
        repeat = clone(r, f, "repeat")
        all_ids = set().union(*(file_ids(f, ref) for ref in f.maps))
        r.hydrate(repeat, all_ids)
        if isolation:
            configure_isolation(repeat)
        r.g(repeat, "remote", "set-url", "origin", r.output / "absent-repeat")
        r.inventory(repeat, "repeat-absent-term", {info["absent"]})
        result, accounting, records = r.trace(repeat, "repeat", *args, mode=mode, ok=False)
        if isolation:
            assert_isolation(records, [info["absent"]])
        require(result.returncode == expected.returncode, "unreachable unpromised term changed full-clone outcome")
        require(info["absent"] in set().union(*(set(ids) for ids in fetched_ids(accounting))),
                "repeat did not request absent term")
        compare_trees(r, full, repeat, revision, "repeat-result")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jj", required=True, help="jj executable to test (not necessarily on PATH)")
    parser.add_argument("--git", required=True, help="real Git executable to forward to")
    parser.add_argument("--case", choices=("all-before-merge", *CASES), required=True)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory on disposable storage")
    args = parser.parse_args()
    jj, git = shutil.which(args.jj), shutil.which(args.git)
    if not jj or not git:
        parser.error("--jj and --git must name executable files")
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must not exist; evidence is never overwritten")
    output.mkdir(parents=True)
    selected = CASES if args.case == "all-before-merge" else (args.case,)
    results = []
    for case in selected:
        try:
            r = Run(str(Path(jj).resolve()), str(Path(git).resolve()), output / case)
            if case == "G-declarations":
                declarations_case(r)
            elif case == "G-invalid-promisor":
                invalid_promisor_case(r)
            elif case in ("G-shared", "G-fallback"):
                transport_case(r, case)
            elif case == "G-isolation":
                isolation_case(r)
            elif case in ("B-fold-virtual-paths", "B-rewrite-virtual-paths", "B-rule-overrides-virtual-paths"):
                virtual_paths_case(r, case)
            elif case in ("F-vb-unpromised", "E-vb-promised", "E-vb-promised-no-lazy-fetch"):
                virtual_case(r, case)
            elif case == "E-stderr":
                # Compare actual results without and with stderr replacement in
                # separate fresh runs, including the inherited classifier env.
                for variant in ("F-vb-unpromised", "E-vb-promised", "E-vb-promised-no-lazy-fetch"):
                    statuses = []
                    for mode in ("forward", "fixed-stderr"):
                        sub = Run(r.jj, r.git, r.output / (variant + "-" + mode))
                        statuses.append(virtual_case(sub, variant, mode))
                    require(statuses[0] == statuses[1], "stderr replacement changed result")
            elif case.startswith("E-"):
                errors_case(r, case)
            else:
                ordinary_case(r, case)
            results.append(dict(case=case, status="passed"))
        except Exception as error:
            evidence = output / case
            evidence.mkdir(exist_ok=True)
            (evidence / "failure.txt").write_text(traceback.format_exc())
            results.append(dict(case=case, status="failed", error=str(error)))
        write_json(output / "results.json", results)
        print(json.dumps(results[-1]), flush=True)
    return int(any(row["status"] != "passed" for row in results))


if __name__ == "__main__":
    sys.exit(main())
