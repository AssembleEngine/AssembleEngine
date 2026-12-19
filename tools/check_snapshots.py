"""Check snapshots with debug binaries, or use --long with release binaries."""

import argparse
import json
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
    assert b"AEDIFF" in data
    broken = data.copy()
    broken[broken.index(b"AEDIFF") + 32] ^= 8
    replay.write_bytes(broken)
    assert "3 checkpoints match" in run("--replay", replay, "--seek", "24", "--verify")
    data[data.index(b"AESNAP") + 32] ^= 8
    replay.write_bytes(data)
    assert "6 checkpoints match" in run("--replay", replay, "--seek", "15", "--verify")
    assert "3 checkpoints match" in run("--replay", replay, "--seek", "24", "--verify")


def wait_for_checkpoint(path, tick, processes):
    """Follow complete records in the relay log, even across buffered writes."""
    deadline = time.monotonic() + 600
    with path.open("rb") as stream:
        stream.seek(8)  # AEREP magic
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in processes.values()):
                raise RuntimeError("game ended before the requested join")
            at = stream.tell()
            record = stream.read(5)
            if len(record) == 5:
                size = int.from_bytes(record[1:], "little")
                payload = stream.read(size)
                if len(payload) == size:
                    if record[0] == 3 and int.from_bytes(payload[:8], "little") >= tick:
                        return
                    continue
            stream.seek(at)
            time.sleep(0.2)
    raise TimeoutError(f"no agreed checkpoint at tick {tick}")


def check_join(root, window=False, large=False, slow=False, long_match=False):
    large = large or long_match
    binaries = BIN.with_name("release") if long_match else BIN
    end = 10800 if long_match else 600 if large else 210 if slow else 400
    history = root / "history.aerep"
    processes = {}

    def start(name, binary, *args):
        with (root / name).open("w") as log:
            processes[name] = subprocess.Popen(
                [binary, *args], stderr=subprocess.STDOUT, stdout=log,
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
        spectators = 1 if window or large or slow else 3
        start("relay", binaries / "ae-relay", "--players", "1", "--spectators", str(spectators),
              "--ticks", str(end), "--bind", "127.0.0.1:0",
              *(["--record", history] if long_match else []))
        wait_for(f"spectator {spectators - 1}: --invite")
        addr = re.search(r"relay on ([^ ]+): waiting", log("relay"))[1]
        invites = re.findall(r"--invite (\S+)", log("relay"))

        if slow:
            # The next checkpoint comes after the log has caught up. The
            # recipient should cancel before player zero captures anything.
            common = ["--game", "sandbox", "--units", "48", "--checkpoint-every", "150",
                      "--connect", addr, "--trust-player-zero"]
            start("donor", HEADLESS, *common, "--invite", invites[0])
            wait_for("players joined; game")
            time.sleep(0.5)
            start("recipient", HEADLESS, *common, "--invite", invites[1])
            for name, process in processes.items():
                if process.wait(timeout=30):
                    raise RuntimeError(f"{name} failed")
            assert "received join snapshot" not in log("relay")
            assert "joined from snapshot" not in log("recipient")
            assert "in sync" in log("relay")
            return

        if large:
            common = ["--game", "skirmish", "--content", "games/skirmish/content",
                      "--map-cells", "256", "--nav", "land", "--units", "0",
                      "--param-hi", str((2048 >> 8) | (10000 << 8)), "--script", "bot",
                      "--connect", addr, "--trust-player-zero"]
            headless = binaries / "ae-headless"
            start("donor", headless, *common, "--invite", invites[0], "--workers", "4")
            wait_for("players joined; game")
            if long_match:
                wait_for_checkpoint(history, 3600, processes)
            else:
                time.sleep(4)
            start("recipient", headless, *common, "--invite", invites[1], "--workers", "8")
            for name, process in processes.items():
                if process.wait(timeout=600 if long_match else 180):
                    raise RuntimeError(f"{name} failed")
            offer = re.search(r"received join snapshot at tick (\d+) \((\d+) bytes\)", log("relay"))
            assert offer, "no complete snapshot"
            tick, size = map(int, offer.groups())
            assert f"joined from snapshot at tick {tick}" in log("recipient")
            adopted = re.search(r"adopted local command replay at tick (\d+)", log("recipient"))
            assert adopted, "local replay never caught up"
            switched = int(adopted[1])
            print(f"Joined at tick {tick} with {size:,} bytes, adopted local replay at tick {switched}", flush=True)
            if long_match:
                live = re.search(r"snapshot reached live play at tick ([0-9]+) during command replay", log("recipient"))
                assert live, "the foreground never reached live play during replay"
                assert 3600 <= tick < int(live[1]) < switched < end - 30, "no live handoff before the last checkpoint"
                print(f"Foreground reached live play at tick {live[1]}")
            for name in ("donor", "recipient"):
                assert f"{end} ticks," in log(name)
            assert "in sync" in log("relay")
            assert re.findall(r"digest ([a-f0-9]{16})", log("donor"))[-1] == re.findall(
                r"digest ([a-f0-9]{16})", log("recipient"))[-1]
            return

        if window:
            # Share the checkout's packaged map across both clients.
            maps = Path("games/skirmish/maps")
            package = maps / "mesas"
            cells = json.loads((package / "map.json").read_text())["cells"]
            common = ["--package", package, "--content", "games/skirmish/content",
                      "--connect", addr, "--trust-player-zero"]
            param_hi = ((cells * 8) >> 8) | (32 << 8)
            start("donor", HEADLESS, *common, "--invite", invites[0], "--game", "skirmish",
                  "--units", "0", "--param-hi", str(param_hi), "--workers", "1", "--script", "bot")
            wait_for("players joined; game")
            time.sleep(1)
            start("window", BIN / "ae-client", *common, "--invite", invites[1],
                  "--units", "32", "--workers", "2", "--seconds", "7", "--no-audio",
                  "--tileset", "none", "--no-water", "--no-shadows")
            for name, process in processes.items():
                if process.wait(timeout=90):
                    raise RuntimeError(f"{name} failed")
            assert "joined from snapshot" in log("window")
            assert "adopted local command replay" in log("window")
            assert "client module: 0 errors" in log("window")
            assert "validation: 0 errors, 0 warnings" in log("window")
            assert "in sync" in log("relay")
            return

        def join(index, name, rows, trust=True):
            start(name, HEADLESS, "--game", "sandbox", "--units", "48",
                  "--workers", "2" if index == 0 else "1", "--range-rows", str(rows),
                  "--connect", addr, "--invite", invites[index],
                  *(["--outage", "0.5,3.5"] if index == 0 else []),
                  *(["--trust-player-zero"] if trust else []))

        join(0, "donor", 16)
        wait_for("players joined; game")
        wait_for("player 0 is back at tick")
        time.sleep(1)
        assert "received join snapshot" not in log("relay")
        join(1, "recipient", 16)
        wait_for("received join snapshot")
        join(2, "fallback", 32)
        join(3, "log_only", 16, trust=False)
        for name, process in processes.items():
            if process.wait(timeout=30):
                raise RuntimeError(f"{name} failed")
        assert "joined from snapshot" in log("recipient")
        assert "adopted local command replay" in log("recipient")
        assert log("relay").count("received join snapshot") == 1
        assert "snapshot rejected" in log("fallback")
        assert "joined from snapshot" not in log("log_only")
        assert "snapshot rejected" not in log("log_only")
        assert "in sync" in log("relay")
        digests = [re.findall(r"digest ([a-f0-9]{16})", log(name))[-1]
                   for name in ("donor", "recipient", "fallback", "log_only")]
        assert len(set(digests)) == 1
    except Exception:
        for name in processes:
            print(name, log(name)[-1500:])
        raise
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", action="store_true", help="also run a windowed Skirmish join")
    parser.add_argument("--large", action="store_true", help="also join a 10,000-per-side Skirmish match")
    parser.add_argument("--long", action="store_true", help="only run the release 20,000-unit late join after tick 3600")
    options = parser.parse_args()
    with TemporaryDirectory() as directory:
        if options.long:
            check_join(Path(directory), long_match=True)
            print("Long-match join and final digests passed")
            raise SystemExit(0)
        check_files(Path(directory))
        check_join(Path(directory))
        check_join(Path(directory), slow=True)
        if options.large:
            check_join(Path(directory), large=True)
        if options.window:
            check_join(Path(directory), window=True)
    print("Save, load, replay seek, late join and command log fallback passed")
