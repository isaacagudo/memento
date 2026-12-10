"""Automatic updates of ``memento worker`` (ADR 0023).

With ``memento worker --follow BRANCH`` the command becomes a small supervisor: it starts the real worker as a child
process and starts it again when the child asks for it (exit code RESTART) or dies. The child follows one branch of
memento's repository: every few minutes, or when memento asks, it looks up the branch's latest commit with
``git ls-remote``; when it differs from the installed one it installs that exact commit into its own Python
environment (uv when there is one, else pip), checks that the new code imports, and restarts once no run is in
progress. If the new code fails to start, the supervisor puts the previous commit back.

Only branch names of the configured repository are accepted, never a commit or a URL from a request: a commit pushed
to a fork is reachable from the parent repository by its hash, a branch head is not.
"""

import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

log = logging.getLogger("memento.update")

PACKAGE = "memento-photos"
EXTRAS = "restore,vision"
SOURCE = "https://github.com/isaacagudo/memento"
RESTART = 75                 # the child's exit code that asks the supervisor for a restart
STARTUP_GRACE = 90           # seconds: a child that dies sooner after an update is rolled back
CHILD_ENV = "MEMENTO_WORKER_CHILD"
BRANCH_RE = re.compile(r"^(?!-)(?!.*\.\.)[A-Za-z0-9._/-]{1,100}$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
HISTORY = 8


class UpdateError(Exception):
    """An update could not be made; the installed code is unchanged."""


def source():
    """The repository updates come from: memento's own, or MEMENTO_UPDATE_SOURCE (set on the worker machine only,
    for a mirror or the tests)."""
    return os.environ.get("MEMENTO_UPDATE_SOURCE") or SOURCE


def check_branch(name):
    if not isinstance(name, str) or not BRANCH_RE.match(name) or name.endswith((".lock", "/")):
        raise UpdateError("not a branch name: %r" % name)
    return name


def installed(python=None):
    """(commit, why not updatable): the commit memento was installed from, read in a fresh interpreter so it is the
    code on disk and not the code running. why: None when the install came from a git repository."""
    code = ("import json, importlib.metadata as m\n"
            "d = m.distribution(%r)\n"
            "print(d.read_text('direct_url.json') or '{}')" % PACKAGE)
    try:
        out = subprocess.run([python or sys.executable, "-I", "-c", code], capture_output=True, text=True,
                             timeout=60)
        info = json.loads(out.stdout or "{}") if out.returncode == 0 else {}
    except (OSError, ValueError, subprocess.SubprocessError):
        info = {}
    sha = (info.get("vcs_info") or {}).get("commit_id")
    if sha and SHA_RE.match(sha):
        return sha, None
    if (info.get("dir_info") or {}).get("editable"):
        return None, "memento is installed from a folder (editable); updates need an install from the repository"
    return None, "memento was not installed from its git repository; install it once with uv pip install " \
                 "\"memento-photos[restore,vision] @ git+%s@main\"" % source()


class State:
    """What the updater remembers across restarts, in a JSON file next to the worker token."""

    def __init__(self, path):
        self.path = os.path.abspath(os.path.expanduser(path))
        self._lock = threading.Lock()

    def read(self):
        try:
            with open(self.path) as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def update(self, **changes):
        with self._lock:
            data = self.read()
            for k, v in changes.items():
                if v is None:
                    data.pop(k, None)
                else:
                    data[k] = v
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, self.path)
            return data


class Installer:
    """Resolves a branch and installs a commit into this Python environment. Replaced by a fake in the tests."""

    def __init__(self, python=None):
        self.python = python or sys.executable

    def resolve(self, branch):
        """The commit at the head of 'branch' in the repository."""
        if not shutil.which("git"):
            raise UpdateError("git is not installed on this machine")
        try:
            out = subprocess.run(["git", "ls-remote", "--heads", source(), "refs/heads/" + branch],
                                 capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as err:
            raise UpdateError("cannot reach %s: %s" % (source(), err))
        if out.returncode != 0:
            raise UpdateError("cannot read %s: %s" % (source(), (out.stderr or "").strip()[-300:]))
        for line in out.stdout.splitlines():
            sha, _, ref = line.partition("\t")
            if ref == "refs/heads/" + branch and SHA_RE.match(sha):
                return sha
        raise UpdateError("there is no branch %r in %s" % (branch, source()))

    def command(self, sha):
        spec = "%s[%s] @ git+%s@%s" % (PACKAGE, EXTRAS, source(), sha)
        uv = shutil.which("uv")
        if uv:
            return [[uv, "pip", "install", "--python", self.python, "--reinstall-package", PACKAGE, spec]]
        probe = subprocess.run([self.python, "-I", "-c", "import pip"], capture_output=True)
        if probe.returncode != 0:     # a venv made by uv has no pip
            raise UpdateError("neither uv nor pip is available to install the update; install uv (brew install uv)")
        return [[self.python, "-m", "pip", "install", "--force-reinstall", "--no-deps", spec],
                [self.python, "-m", "pip", "install", spec]]     # then any new dependency

    def install(self, sha):
        """Install commit 'sha'; returns the installer's output (tail). Raises UpdateError."""
        if not SHA_RE.match(sha or ""):
            raise UpdateError("not a commit: %r" % sha)
        tail = ""
        for cmd in self.command(sha):
            log.info("update: %s", " ".join(cmd))
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            except (OSError, subprocess.SubprocessError) as err:
                raise UpdateError("the installer did not run: %s" % err)
            tail = ((out.stdout or "") + (out.stderr or ""))[-2000:]
            if out.returncode != 0:
                raise UpdateError("the install failed:\n%s" % tail.strip())
        return tail

    def check(self, sha):
        """The installed code imports and comes from 'sha'."""
        code = "import memento.cli, memento.restore.worker, memento.restore.engine, memento.restore.update"
        try:
            out = subprocess.run([self.python, "-I", "-c", code], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as err:
            raise UpdateError("the new code could not be checked: %s" % err)
        if out.returncode != 0:
            raise UpdateError("the new code does not load:\n%s" % (out.stderr or "").strip()[-1500:])
        got, _ = installed(self.python)
        if got != sha:
            raise UpdateError("the install left commit %s instead of %s" % ((got or "unknown")[:12], sha[:12]))

    def commit(self):
        return installed(self.python)


class Updater:
    """The child's side: follows a branch, installs new commits, asks for a restart when idle.

    state: State; installer: Installer; idle(): True when no run is in progress; restart(reason): stops the server
    so the supervisor starts the new code (set by the worker app)."""

    def __init__(self, state, installer=None, every=15 * 60, branch=None):
        self.state, self.installer = state, installer or Installer()
        self.every = every
        self.commit, self.why_not = self.installer.commit()
        if branch:
            self.state.update(branch=check_branch(branch))
        self.phase, self.error, self.log_tail = "idle", None, ""
        self.target = None
        self.restart = None             # set by the worker app: restart(reason)
        self._lock = threading.Lock()
        self._busy = False
        self._wake = threading.Event()
        self._stop = False
        self._thread = None

    @property
    def branch(self):
        return self.state.read().get("branch") or "main"

    def status(self):
        st = self.state.read()
        return {"available": self.why_not is None, "reason": self.why_not, "branch": self.branch,
                "commit": self.commit, "source": source(), "every_minutes": round(self.every / 60) if self.every else 0,
                "phase": self.phase, "target": self.target, "error": self.error, "log": self.log_tail or None,
                "last_check": st.get("last_check"),
                "latest": (st.get("latest") or {}).get("sha") if (st.get("latest") or {}).get("branch") == self.branch
                else None,
                "history": st.get("history", []),
                "rolled_back": st.get("rolled_back")}

    def start(self):
        """The periodic check (when 'every' is set), in a daemon thread."""
        if self._thread is None and self.why_not is None:
            self._thread = threading.Thread(target=self._loop, name="memento-update", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop = True
        self._wake.set()

    def started(self):
        """The server is up: this commit starts, so a restart after an update is confirmed."""
        st = self.state.read()
        if st.get("pending"):
            log.info("update to %s confirmed", (self.commit or "?")[:12])
            self.state.update(pending=None, started_at=time.time())

    def _loop(self):
        while not self._stop:
            if self.every:
                self.check_now(reason="scheduled check")
            self._wake.wait(self.every or 3600)
            self._wake.clear()

    def check_now(self, branch=None, reason="asked from memento", wait=False):
        """Look at the branch (switching to 'branch' when given) and update when its head moved. Runs in a thread
        unless wait; returns the status."""
        if self.why_not:
            raise UpdateError(self.why_not)
        if branch:
            check_branch(branch)
        with self._lock:
            if self._busy:
                raise UpdateError("an update is already in progress (%s)" % self.phase)
            self._busy = True
        if branch and branch != self.branch:
            self.state.update(branch=branch)
            log.info("update: now following branch %s", branch)
        if wait:
            self._run(reason)
        else:
            threading.Thread(target=self._run, args=(reason,), name="memento-update-now", daemon=True).start()
        return self.status()

    def _run(self, reason):
        try:
            self._update(reason)
        except UpdateError as err:
            self.phase, self.error = "failed", str(err)
            log.warning("update failed: %s", err)
        except Exception as err:  # noqa: BLE001  never let the thread die silently
            self.phase, self.error = "failed", "%s: %s" % (type(err).__name__, err)
            log.exception("update failed")
        finally:
            with self._lock:
                self._busy = False

    def _update(self, reason):
        branch = self.branch
        self.phase, self.error, self.target = "checking", None, None
        sha = self.installer.resolve(branch)
        st = self.state.update(last_check=time.time(), latest={"branch": branch, "sha": sha})
        if sha == self.commit:
            self.phase = "up to date"
            return
        failed = st.get("failed") or {}
        if sha in failed and reason == "scheduled check":
            self.phase, self.error = "failed", "commit %s failed before: %s" % (sha[:12], failed[sha])
            return
        self.target = sha
        log.info("update (%s): branch %s moved from %s to %s; installing", reason, branch, (self.commit or "?")[:12],
                 sha[:12])
        self.phase = "installing"
        try:
            self.log_tail = self.installer.install(sha)
            self.phase = "checking the new code"
            self.installer.check(sha)
        except UpdateError as err:
            failed[sha] = str(err).splitlines()[0][:200]
            self.state.update(failed=dict(list(failed.items())[-HISTORY:]))
            self._put_back()
            raise
        history = ([{"from": self.commit, "to": sha, "branch": branch, "at": time.time()}]
                   + (st.get("history") or []))[:HISTORY]
        self.state.update(pending=True, previous=self.commit, history=history, rolled_back=None)
        self.phase = "waiting for the run in progress"
        if self.restart:
            self.restart("updated to %s (%s)" % (sha[:12], branch))

    def _put_back(self):
        """After a failed install: the commit that was running goes back, so the next start is the known one."""
        if not self.commit:
            return
        try:
            got, _ = self.installer.commit()
            if got != self.commit:
                log.warning("update: putting %s back", self.commit[:12])
                self.installer.install(self.commit)
        except UpdateError as err:
            log.error("update: could not put %s back: %s", self.commit[:12], err)


# ---------------------------------------------------------------- the supervisor (parent process)

def supervise(argv, state_path, installer=None, popen=subprocess.Popen, sleep=time.sleep, out=sys.stdout):
    """Run ``python -m memento <argv>`` as a child and start it again when it asks (RESTART) or dies. Returns the
    exit code to quit with. A child that dies within STARTUP_GRACE seconds of an update gets the previous commit
    back; a child that dies that soon twice in a row without an update stops the supervisor."""
    installer = installer or Installer()
    state = State(state_path)
    env = dict(os.environ, **{CHILD_ENV: "1"})
    quick_failures = 0
    child = None

    def forward(sig, frame):          # 'kill' or a closing terminal: the child goes first
        if child and child.poll() is None:
            child.send_signal(sig)
    old_term = signal.signal(signal.SIGTERM, forward) if threading.current_thread() is threading.main_thread() \
        else None
    try:
        while True:
            started = time.time()
            child = popen([installer.python, "-m", "memento", *argv], env=env)
            try:
                code = child.wait()
            except KeyboardInterrupt:     # Ctrl+C reaches the child too: it stops its run and quits
                try:
                    code = child.wait()
                except KeyboardInterrupt:
                    child.kill()
                    code = child.wait()
                return 130
            if code == RESTART:
                quick_failures = 0
                print("memento worker: restarting with the new code", file=out, flush=True)
                continue
            if code in (0, 130, -signal.SIGINT, -signal.SIGTERM):
                return 0 if code in (0, -signal.SIGTERM) else 130
            lived = time.time() - started
            st = state.read()
            if st.get("pending") and lived < STARTUP_GRACE:
                prev = st.get("previous")
                bad, _ = installer.commit()
                print("memento worker: the new code (%s) stopped after %.0f s; putting %s back"
                      % ((bad or "?")[:12], lived, (prev or "?")[:12]), file=out, flush=True)
                failed = st.get("failed") or {}
                if bad:
                    failed[bad] = "stopped at start (exit code %s)" % code
                state.update(pending=None, failed=failed, rolled_back={"from": bad, "to": prev, "at": time.time()})
                if not prev:
                    print("memento worker: no earlier commit known; reinstall memento by hand", file=out, flush=True)
                    return code
                try:
                    installer.install(prev)
                except UpdateError as err:
                    print("memento worker: could not put it back: %s" % err, file=out, flush=True)
                    return code
                continue
            quick_failures = quick_failures + 1 if lived < STARTUP_GRACE else 1
            if quick_failures >= 2:
                print("memento worker: stopped twice within %d s (exit code %s); not starting it again"
                      % (STARTUP_GRACE, code), file=out, flush=True)
                return code
            print("memento worker: stopped (exit code %s); starting it again" % code, file=out, flush=True)
            sleep(3)
    finally:
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
