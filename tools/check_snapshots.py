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


class Game:
    """A relay and its clients, each with a log file under `root/name`."""

    def __init__(self, root, name, *relay):
        self.root = root / name
        self.root.mkdir()
        self.processes = {}
        self.start("relay", BIN / "ae-relay", "--bind", "127.0.0.1:0", *relay)
        self.wait_for("relay", "waiting for")
        seats = sum(int(relay[relay.index(flag) + 1]) for flag in ("--players", "--spectators") if flag in relay)
        deadline = time.monotonic() + 30
        while len(self.invites()) < seats:
            if time.monotonic() > deadline:
                raise RuntimeError("the relay printed no invites")
            time.sleep(0.05)
        self.addr = re.search(r"relay on ([^ ]+): waiting", self.log("relay"))[1]

    def invites(self):
        return re.findall(r"--invite (\S+)", self.log("relay"))

    def start(self, name, binary, *args):
        with (self.root / name).open("w") as log:
            self.processes[name] = subprocess.Popen([binary, *args], stderr=subprocess.STDOUT, stdout=log)

    def client(self, name, seat, *args):
        self.start(name, HEADLESS, "--game", "sandbox", "--units", "32", "--workers", "1",
                   "--connect", self.addr, "--invite", self.invites()[seat], *args)

    def bot(self, name, seat, *args):
        """Skirmish with 200 units a side, the seat's bot giving the orders."""
        self.start(name, HEADLESS, "--game", "skirmish", "--content", "games/skirmish/content",
                   "--map-cells", "256", "--nav", "land", "--units", "0",
                   "--param-hi", str((2048 >> 8) | (200 << 8)), "--script", "bot", "--workers", "2",
                   "--connect", self.addr, "--invite", self.invites()[seat], "--trust-images", *args)

    def log(self, name):
        return (self.root / name).read_text()

    def wait_for(self, name, message, seconds=30):
        deadline = time.monotonic() + seconds
        while message not in self.log(name):
            if time.monotonic() > deadline or any(p.poll() for p in self.processes.values()):
                self.dump()
                raise RuntimeError(f"{name} never said: {message}")
            time.sleep(0.05)

    def kill(self, name):
        """As a crash: nothing is said to the relay."""
        process = self.processes.pop(name)
        process.kill()
        process.wait()

    def fails(self, name, seconds=30):
        """Wait for one that must not succeed."""
        if self.processes.pop(name).wait(timeout=seconds) == 0:
            self.dump()
            raise RuntimeError(f"{name} did not fail")

    def finish(self, seconds=60):
        try:
            for name, process in self.processes.items():
                if process.wait(timeout=seconds):
                    raise RuntimeError(f"{name} failed")
        except Exception:
            self.dump()
            raise
        finally:
            self.stop()

    def stop(self):
        for process in self.processes.values():
            if process.poll() is None:
                process.kill()
            process.wait()

    def dump(self):
        for path in sorted(self.root.iterdir()):
            print(path.name, path.read_text()[-1500:])

    def final(self, name):
        return re.findall(r"digest ([a-f0-9]{16})", self.log(name))[-1]


def check_rejoin(root):
    """Player zero's client dies and a new one takes its seat: player one
    gives the image, and the new client's own replay replaces it."""
    end = 400
    game = Game(root, "rejoin", "--players", "2", "--ticks", str(end))
    try:
        game.bot("zero", 0)
        game.bot("one", 1)
        game.wait_for("relay", "players joined; game")
        time.sleep(2)
        game.kill("zero")
        # More than a checkpoint: a round passes that no client of the seat
        # ran, and the relay must not count it against the one that joins.
        time.sleep(1.5)
        game.bot("again", 0)
        game.finish()
    finally:
        game.stop()
    relay, again = game.log("relay"), game.log("again")
    assert re.search(r"received join snapshot at tick \d+ \(\d+ bytes\) from player 1", relay), relay[-1500:]
    assert "joined from snapshot" in again and "adopted local command replay" in again, again[-1500:]
    assert f"{end} ticks," in again and game.final("again") == game.final("one")
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_unfinished(root):
    """A player joins again and its replay, held to five ticks a second,
    cannot catch up: the game ends on the image's world, and says so."""
    end = 300
    game = Game(root, "unfinished", "--players", "2", "--ticks", str(end))
    try:
        game.bot("zero", 0)
        game.bot("one", 1)
        game.wait_for("relay", "players joined; game")
        time.sleep(2)
        game.kill("one")
        save = root / "unchecked.aesnap"
        game.bot("again", 1, "--join-replay-hz", "5", "--save", save)
        game.finish()
    finally:
        game.stop()
    relay, again = game.log("relay"), game.log("again")
    assert "joined from snapshot" in again and "adopted local command replay" not in again, again[-1500:]
    assert f"the game ended at tick {end} on the snapshot's world" in again, again[-1500:]
    assert "not written" in again and not save.exists(), again[-1500:]
    assert f"{end} ticks," in again and game.final("again") == game.final("zero")
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_resume(root):
    """A network game saved at its end, and another begun from the save: it
    ends where one uninterrupted run without orders does."""
    save = root / "network.aesnap"
    whole = digest(run("--ticks", "150"))[-16:]
    game = Game(root, "saved", "--players", "2", "--ticks", "60")
    try:
        game.client("zero", 0, "--save", save)
        game.client("one", 1)
        game.finish()
    finally:
        game.stop()
    game = Game(root, "resumed", "--players", "2", "--spectators", "2", "--ticks", "150", "--resume", save)
    try:
        # Nobody joins a saved game without taking the relay's image.
        game.client("refused", 2)
        game.fails("refused")
        assert "--trust-images" in game.log("refused"), game.log("refused")[-1500:]
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images")
        game.wait_for("relay", "players joined; game")
        time.sleep(1)
        # One who comes later loads the save, then runs the bundles since.
        game.client("late", 3, "--trust-images")
        game.finish()
    finally:
        game.stop()
    relay = game.log("relay")
    for name in ("zero", "one", "late"):
        assert "resumed from the relay's save at tick 60" in game.log(name), game.log(name)[-1500:]
        assert "150 ticks," in game.log(name) and game.final(name) == whole, (name, game.final(name), whole)
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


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
                      "--connect", addr, "--trust-images"]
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
                      "--connect", addr, "--trust-images"]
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
                      "--connect", addr, "--trust-images"]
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
                  *(["--trust-images"] if trust else []))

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
        check_rejoin(Path(directory))
        check_unfinished(Path(directory))
        check_resume(Path(directory))
        if options.large:
            check_join(Path(directory), large=True)
        if options.window:
            check_join(Path(directory), window=True)
    print("Save, load, replay seek, late join, rejoin, resume and command log fallback passed")
