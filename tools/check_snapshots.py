"""Run the sandbox snapshot checks from the checkout after building both debug binaries."""

import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time


BIN = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug"
HEADLESS = BIN / "ae-headless"


def run(*args):
    result = subprocess.run(
        [HEADLESS, "--game", "sandbox", "--workers", "1", "--units", "32", *args],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-1000:])
    return result.stdout


def digest(output):
    return re.findall(r"digest ([a-f0-9]{32})", output)[-1]


def check_files(root):
    save = root / "game.aesnap"
    replay = root / "game.aerep"
    run("--ticks", "4", "--save", save)
    assert digest(run("--load", save, "--ticks", "8")) == digest(run("--ticks", "12"))
    run("--ticks", "33", "--checkpoint-every", "3", "--snapshot-every", "12", "--record", replay)
    assert "11 checkpoints match" in run("--replay", replay, "--verify")
    assert "3 checkpoints match" in run("--replay", replay, "--seek", "24", "--verify")
    data = bytearray(replay.read_bytes())
    data[data.index(b"AESNAP") + 32] ^= 8
    replay.write_bytes(data)
    assert "6 checkpoints match" in run("--replay", replay, "--seek", "15", "--verify")


def check_join(root):
    processes = {}
    env = {**os.environ, "AE_TRUST_PLAYER_ZERO": "1"}

    def start(name, binary, *args):
        with (root / name).open("w") as log:
            processes[name] = subprocess.Popen(
                [binary, *args], stderr=subprocess.STDOUT, stdout=log, env=env,
            )

    def log(name):
        return (root / name).read_text()

    def wait_for(message):
        deadline = time.monotonic() + 30
        while message not in log("relay"):
            if time.monotonic() > deadline or any(p.poll() is not None for p in processes.values()):
                raise RuntimeError(f"relay failed while waiting for {message}")
            time.sleep(0.05)

    try:
        start("relay", BIN / "ae-relay", "--players", "1", "--spectators", "2",
              "--ticks", "260", "--bind", "127.0.0.1:0")
        wait_for("spectator 1: --invite")
        addr = re.search(r"relay on ([^ ]+): waiting", log("relay"))[1]
        invites = re.findall(r"--invite (\S+)", log("relay"))

        def join(index, name, rows):
            start(name, HEADLESS, "--game", "sandbox", "--units", "48",
                  "--workers", "2" if index == 0 else "1", "--range-rows", str(rows),
                  "--connect", addr, "--invite", invites[index], "--snapshot-every", "90")

        join(0, "donor", 16)
        wait_for("received join snapshot")
        join(1, "recipient", 16)
        join(2, "fallback", 32)
        for name, process in processes.items():
            if process.wait(timeout=30):
                raise RuntimeError(f"{name} failed")
        assert "joined from snapshot" in log("recipient")
        assert "snapshot rejected" in log("fallback")
        assert "in sync" in log("relay")
        digests = [re.findall(r"digest ([a-f0-9]{16})", log(name))[-1]
                   for name in ("donor", "recipient", "fallback")]
        assert len(set(digests)) == 1
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
            process.wait()


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_files(Path(directory))
        check_join(Path(directory))
    print("Save, load, replay seek, late join and command log fallback passed")
