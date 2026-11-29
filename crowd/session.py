import argparse
import contextlib
import getpass
import io
import importlib
import json
import os
import stat
import sys
from pathlib import Path

from . import __main__ as cli
from .api import Client, Error


COMMANDS = {
    "prepare",
    "status",
    "probe",
    "inventory",
    "bind",
    "drafts",
    "reconcile",
    "stage-exams",
    "stage",
    "upload",
    "sync",
    "watch",
    "adjudicate",
    "approve-pilot",
    "validate",
    "launch",
    "close",
    "settle",
    "export",
    "refresh-projects",
    "replace-qc-reviews",
    "import-human-reviews",
    "import-assisted-reviews",
}
READ_COMMANDS = {"status", "probe", "inventory", "validate"}
DRY_COMMANDS = {
    "drafts",
    "upload",
    "settle",
    "close",
    "refresh-projects",
    "replace-qc-reviews",
    "import-human-reviews",
    "import-assisted-reviews",
}


def consume_token_file(path):
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise Error("Token file must be a regular single-link file owned by this user with mode 0600")
        if not 1 <= info.st_size <= 8192:
            raise Error("Token file must be nonempty and at most 8192 bytes")
        raw = os.read(descriptor, 8193)
        current = os.stat(path, follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise Error("Token file changed during consumption; no content printed")
        os.unlink(path)
        if len(raw) > 8192:
            raise Error("Consumed file exceeded size limit; file removed")
        token = raw.decode("utf-8").strip()
        if not token or any(c.isspace() for c in token):
            raise Error("Consumed file did not contain one token; file removed")
        return token
    except OSError:
        raise Error("Cannot securely consume token file; no content printed") from None
    except UnicodeError:
        raise Error("Consumed file was not UTF-8; file removed") from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


class GuardedClient:
    def __init__(self, token):
        if not token or len(token) > 8192 or any(c.isspace() for c in token):
            raise Error("Invalid token format; no content printed")
        os.environ["YATASKS_TOKEN"] = token
        try:
            self.client = Client()
        finally:
            os.environ.pop("YATASKS_TOKEN", None)
        self.allow_mutation = False

    def clean(self, value):
        return self.client.clean(value)

    def request(self, method, path, payload=None, params=None):
        if method != "GET" and not self.allow_mutation:
            raise Error("Non-GET request refused; explicit allow_mutation:true is required")
        return self.client.request(method, path, payload, params)

    def close(self):
        self.allow_mutation = False
        self.client.opener.close()
        self.client._token = ""


def parse_command(value):
    if isinstance(value, list):
        value = {"args": value}
    if not isinstance(value, dict) or set(value) - {"args", "allow_mutation"}:
        raise Error("Use a JSON argument array or {args:[...],allow_mutation:false}")
    arguments = value.get("args")
    allowed = value.get("allow_mutation", False)
    if (
        type(allowed) is not bool
        or not isinstance(arguments, list)
        or not all(isinstance(a, str) for a in arguments)
    ):
        raise Error("args must contain strings and allow_mutation must be boolean")
    if len(arguments) > 100 or any(len(a) > 8192 or "\x00" in a for a in arguments):
        raise Error("Command arguments exceed limits")
    if arguments == ["exit"]:
        return None, False
    if arguments == ["reload"]:
        return argparse.Namespace(command="reload"), False
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            args = cli.parser().parse_args(arguments)
        except SystemExit:
            raise Error("Invalid CLI arguments; use module --help outside this session") from None
    if args.command not in COMMANDS:
        raise Error("Command is not allowed in an authenticated session")
    read_only = args.command in READ_COMMANDS or args.command in DRY_COMMANDS and not args.apply
    if not read_only and not allowed:
        raise Error("This command changes local or remote state; explicit allow_mutation:true is required")
    return args, allowed


class ProgressStream:
    def __init__(self, client, output):
        self.client = client
        self.output = output
        self.pending = ""
        self.overflow = False

    def write(self, value):
        for part in value.splitlines(keepends=True):
            if not self.overflow:
                self.pending += part
                if len(self.pending) > 200000:
                    self.pending = ""
                    self.overflow = True
            if part.endswith("\n"):
                message = (
                    "Progress line exceeded limit"
                    if self.overflow
                    else self.client.clean(self.pending.rstrip("\n"))
                )
                self.output.write(
                    json.dumps({"type": "progress", "message": message}, ensure_ascii=False) + "\n"
                )
                self.output.flush()
                self.pending = ""
                self.overflow = False
        return len(value)

    def flush(self):
        self.output.flush()


def execute(client, value):
    args, allowed = parse_command(value)
    if args is None:
        return {"exit": True}
    if args.command == "reload":
        from . import templates

        importlib.invalidate_caches()
        importlib.reload(templates)
        importlib.reload(cli)
        return {
            "ok": True,
            "reloaded": ["templates", "__main__"],
            "client_preserved": True,
            "network_called": False,
            "note": "api/workflow/session code requires restart",
        }
    original = cli.Client
    client.allow_mutation = allowed
    cli.Client = lambda: client
    progress = ProgressStream(client, sys.stdout)
    try:
        with contextlib.redirect_stdout(progress), contextlib.redirect_stderr(progress):
            result = cli.run(args)
        return {"ok": True, "command": args.command, "result": client.clean(result)}
    finally:
        cli.Client = original
        client.allow_mutation = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise Error("A PTY is required; refusing a noninteractive credential session")
    token = (
        consume_token_file(args.token_file)
        if args.token_file
        else getpass.getpass("OAuth token: ", stream=sys.stderr).strip()
    )
    client = GuardedClient(token)
    token = None
    print(
        json.dumps(
            {
                "ready": True,
                "token_file_consumed": bool(args.token_file),
                "network_called": False,
                "commands": 'JSON arrays; mutations require explicit allow_mutation:true; exit with ["exit"]',
            }
        ),
        flush=True,
    )
    try:
        while True:
            try:
                line = input("cmd> ")
                if len(line) > 65536:
                    raise Error("Command exceeds size limit")
                result = execute(client, json.loads(line))
                print(json.dumps(client.clean(result), ensure_ascii=False), flush=True)
                if result.get("exit"):
                    break
            except (EOFError, KeyboardInterrupt):
                print(json.dumps({"closed": True}), flush=True)
                break
            except (Error, json.JSONDecodeError) as error:
                message = str(error) if isinstance(error, Error) else "Invalid JSON command"
                print(json.dumps({"error": client.clean(message)[:2000]}, ensure_ascii=False), flush=True)
            except Exception as error:
                print(
                    json.dumps({"error": "Internal " + type(error).__name__ + "; details suppressed"}),
                    flush=True,
                )
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except Error as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        raise SystemExit(2) from None
