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


def refused(*args):
    """What a run that must fail says."""
    try:
        out = run(*args)
    except RuntimeError as e:
        return str(e)
    raise RuntimeError(f"not refused: {args}\n{out[-1000:]}")


def digest(output):
    return re.findall(r"digest ([a-f0-9]{32})", output)[-1]


def check_files(root):
    save = root / "game.aesnap"
    replay = root / "game.aerep"
    run("--ticks", "4", "--save", save)
    assert digest(run("--load", save, "--ticks", "8")) == digest(run("--ticks", "12"))
    run("--ticks", "33", "--checkpoint-every", "3", "--record", replay)
    assert "11 checkpoints match" in run("--replay", replay, "--verify")


def check_another_world(root):
    """A save loads only into the world it is of: the same content, map and
    engine. A replay of another build plays when asked to."""
    content, map_ = root / "content", ("--nav", "land", "--map-cells", "64")
    (content / "data").mkdir(parents=True)
    (content / "data/weapons.json").write_text("1")
    (content / "ui").mkdir()
    save, replay = root / "content.aesnap", root / "other.aerep"
    run("--content", content, *map_, "--ticks", "4", "--save", save)
    (content / "ui/hud.rml").write_text("only drawn")
    run("--content", content, *map_, "--ticks", "4", "--load", save)
    (content / "data/weapons.json").write_text("2")
    said = refused("--content", content, *map_, "--ticks", "4", "--load", save)
    assert "content = " in said and "in the save" in said, said
    (content / "data/weapons.json").write_text("1")
    said = refused("--content", content, "--nav", "land", "--map-cells", "128", "--ticks", "4", "--load", save)
    assert "map_cells = 64 in the save, 128 here" in said, said
    said = refused("--ticks", "4", "--load", save)
    assert "in the save, unset here" in said, said

    run("--ticks", "33", "--checkpoint-every", "3", "--record", replay)
    recorded = replay.read_bytes()
    engine = re.search(rb"\d+\.\d+\.\d+\+[!-~]{7,}?(?=[^!-~])", recorded)[0]
    replay.write_bytes(recorded.replace(engine, b"9" + engine[1:], 1))
    said = refused("--replay", replay, "--verify")
    assert "recorded with engine 9" in said and "--other-engine" in said, said
    assert "11 checkpoints match" in run("--replay", replay, "--verify", "--other-engine")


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
    """Player zero's client dies and a new one takes its seat, from player
    one's image of the world."""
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
    assert "joined from snapshot" in again and "sent away" not in again, again[-1500:]
    assert f"{end} ticks," in again and game.final("again") == game.final("one")
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_image_gone_wrong(root):
    """A player joins again from an image, and its world goes wrong later (a
    fault injected at tick 200): the relay sends that client away, the other
    player's world having run the whole game. The client joins again with a
    new world, and the relay gives it the bundles this time, not an image.
    The game goes on and ends in sync."""
    end = 400
    game = Game(root, "wrong", "--players", "2", "--ticks", str(end))
    try:
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images")
        game.wait_for("relay", "players joined; game")
        time.sleep(2)
        game.kill("one")
        save = root / "again.aesnap"
        game.client("again", 1, "--trust-images", "--inject", "200:Position.x:5", "--save", save)
        game.finish()
    finally:
        game.stop()
    relay, again = game.log("relay"), game.log("again")
    assert "joined from snapshot" in again and "injected a fault" in again, again[-1500:]
    assert "out of sync: sent away at tick" in again and "began from a player's image" in again, again[-1500:]
    assert again.count("joined from snapshot") == 1 and again.count("injected a fault") == 1, again[-1500:]
    assert "player 1 came with a world that differs at tick 210" in relay, relay[-1500:]
    assert "player 1 comes again after its world differed (1 times): by the bundles" in relay, relay[-1500:]
    assert "DESYNC at tick" not in relay, relay[-1500:]
    assert save.exists(), "a world joined again saves like any other"
    assert f"{end} ticks," in again and game.final("again") == game.final("zero")
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_player_out_of_sync(root):
    """One of three players goes wrong, each having run the whole game (a
    fault injected at tick 200). The two others say what is right: the relay
    sends that one away alone, and its client joins again with a new world,
    which the relay lets begin from a player's image. The game goes on and
    ends in sync."""
    end = 400
    game = Game(root, "odd", "--players", "3", "--ticks", str(end))
    try:
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images")
        game.client("two", 2, "--trust-images", "--inject", "200:Position.x:5")
        game.finish()
    finally:
        game.stop()
    relay, two = game.log("relay"), game.log("two")
    assert "player 2 came with a world that differs at tick 210" in relay, relay[-1500:]
    assert "player 2 comes again after its world differed (1 times): by a player's image" in relay, relay[-1500:]
    assert "DESYNC at tick" not in relay, relay[-1500:]
    assert "out of sync: sent away at tick" in two and "began from a player's image" not in two, two[-1500:]
    assert two.count("joined from snapshot") == 1 and two.count("injected a fault") == 1, two[-1500:]
    for name in ("zero", "one"):
        assert "out of sync" not in game.log(name), game.log(name)[-1500:]
        assert f"{end} ticks," in game.log(name) and game.final(name) == game.final("two")
    assert f"{end} ticks," in two
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_no_image_to_give(root):
    """A spectator that takes images joins a game whose only player gives
    none. The relay says at once that no image comes, and the spectator runs
    the bundles from tick 0: it must not wait for an image."""
    end = 300
    game = Game(root, "none", "--players", "1", "--spectators", "1", "--ticks", str(end))
    try:
        game.client("zero", 0)
        game.wait_for("relay", "players joined; game")
        time.sleep(2)
        game.client("watch", 1, "--trust-images")
        game.finish(seconds=30)
    finally:
        game.stop()
    relay, watch = game.log("relay"), game.log("watch")
    assert "received join snapshot" not in relay and "joined from snapshot" not in watch, watch[-1500:]
    assert "did not come" not in watch, "the relay said so, the client did not have to give up"
    assert f"{end} ticks," in watch and game.final("watch") == game.final("zero")
    assert "in sync" in relay and "final digests agree" in relay, relay[-1500:]


def check_image_kept(root):
    """The relay keeps the image a player gave. A second spectator who
    joins while it is young enough gets the same one, and the player is not
    asked again; with `--image-age 2` and three seconds between the two, the
    second gets a new one. A player's client that dies and is started again
    takes the image kept too, of a tick its old client had run past. A world
    sent away drops the image kept: the seat that comes again gets a new one
    although the old was young enough."""
    def kept(relay):
        return [int(tick) for tick in re.findall(r"gets the image kept, of tick (\d+)", relay)]

    def joins(name, gap, *relay):
        game = Game(root, name, "--players", "1", "--spectators", "2", "--ticks", "300", *relay)
        try:
            game.client("zero", 0, "--trust-images")
            game.wait_for("relay", "players joined; game")
            time.sleep(1)
            game.client("first", 1, "--trust-images")
            game.wait_for("relay", "keeps the image of tick")
            time.sleep(gap)
            game.client("second", 2, "--trust-images")
            game.finish()
        finally:
            game.stop()
        relay = game.log("relay")
        ticks = kept(relay)
        assert len(ticks) == 2, relay[-1500:]
        for name, tick in zip(("first", "second"), ticks):
            assert f"joined from snapshot at tick {tick}" in game.log(name), game.log(name)[-1500:]
            assert "300 ticks," in game.log(name) and game.final(name) == game.final("zero")
        assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]
        return relay, ticks

    relay, ticks = joins("kept", 2)
    assert ticks[0] == ticks[1], ticks
    assert relay.count("asks player 0 for an image") == 1 and relay.count("received join snapshot") == 1, relay[-1500:]

    relay, ticks = joins("aged", 3, "--image-age", "2")
    assert ticks[0] < ticks[1], ticks
    assert relay.count("asks player 0 for an image") == 2 and relay.count("received join snapshot") == 2, relay[-1500:]
    assert "asks player 0 for an image of the world: the one kept is" in relay, relay[-1500:]

    end = 400
    game = Game(root, "back", "--players", "2", "--spectators", "1", "--ticks", str(end))
    try:
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images")
        game.wait_for("relay", "players joined; game")
        time.sleep(1)
        game.client("watch", 2, "--trust-images")
        game.wait_for("relay", "keeps the image of tick")
        time.sleep(1.5)
        game.kill("one")
        time.sleep(1.5)
        game.client("again", 1, "--trust-images")
        game.finish()
    finally:
        game.stop()
    relay, again = game.log("relay"), game.log("again")
    ticks = kept(relay)
    assert len(ticks) == 2 and ticks[0] == ticks[1], (ticks, relay[-1500:])
    assert f"player 1 gets the image kept, of tick {ticks[1]}" in relay, relay[-1500:]
    assert relay.count("for an image of the world") == 1, relay[-1500:]
    assert f"joined from snapshot at tick {ticks[1]}" in again and "sent away" not in again, again[-1500:]
    for name in ("again", "watch"):
        assert f"{end} ticks," in game.log(name) and game.final(name) == game.final("zero"), name
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]

    game = Game(root, "dropped", "--players", "3", "--spectators", "1", "--ticks", str(end))
    try:
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images")
        game.client("two", 2, "--trust-images", "--inject", "200:Position.x:5")
        game.wait_for("relay", "players joined; game")
        time.sleep(1)
        game.client("watch", 3, "--trust-images")
        game.finish()
    finally:
        game.stop()
    relay, two = game.log("relay"), game.log("two")
    ticks = kept(relay)
    assert len(ticks) == 2 and ticks[0] < 210 <= ticks[1], (ticks, relay[-1500:])
    assert "player 2 came with a world that differs at tick 210" in relay, relay[-1500:]
    assert "drops the image kept: a world differed" in relay, relay[-1500:]
    assert relay.count("for an image of the world: none is kept") == 2, relay[-1500:]
    assert f"joined from snapshot at tick {ticks[1]}" in two, two[-1500:]
    for name in ("one", "two", "watch"):
        assert f"{end} ticks," in game.log(name) and game.final(name) == game.final("zero"), name
    assert "in sync" in relay and "final digests agree" in relay and "INCOMPLETE" not in relay, relay[-1500:]


def check_image_in_a_desync(root):
    """Two players' worlds differ, each having run the whole game (a fault
    in one): the game is a desync for everyone. A spectator that began from
    an image is told so like the rest, and does not come again."""
    game = Game(root, "desync", "--players", "2", "--spectators", "1", "--ticks", "300")
    try:
        game.client("zero", 0, "--trust-images")
        game.client("one", 1, "--trust-images", "--inject", "200:Position.x:5")
        game.wait_for("relay", "players joined; game")
        time.sleep(2)
        game.client("watch", 2, "--trust-images")
        for name in ("relay", "zero", "one", "watch"):
            game.fails(name)
    finally:
        game.stop()
    watch = game.log("watch")
    assert watch.count("joined from snapshot") == 1 and "sent away" not in watch, watch[-1500:]
    assert "300 ticks," in watch and "DESYNC at tick 210" in watch, watch[-1500:]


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
        # Nor with a world the save is not of, though no other player is here
        # to compare with.
        (root / "more").mkdir()
        (root / "more/data.json").write_text("1")
        game.client("another", 0, "--trust-images", "--content", root / "more")
        game.fails("another")
        assert "content is set here but not in the save" in game.log("another"), game.log("another")[-1500:]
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
            # The next checkpoint is far (tick 150). The recipient was
            # promised an image: it runs no tick while it waits, and begins
            # from the image when player zero has captured it.
            common = ["--game", "sandbox", "--units", "48", "--checkpoint-every", "150",
                      "--connect", addr, "--trust-images"]
            start("donor", HEADLESS, *common, "--invite", invites[0])
            wait_for("players joined; game")
            time.sleep(0.5)
            start("recipient", HEADLESS, *common, "--invite", invites[1])
            for name, process in processes.items():
                if process.wait(timeout=30):
                    raise RuntimeError(f"{name} failed")
            assert "received join snapshot at tick 150" in log("relay")
            assert "joined from snapshot at tick 150" in log("recipient")
            assert "in sync" in log("relay")
            assert re.findall(r"digest ([a-f0-9]{16})", log("donor"))[-1] == re.findall(
                r"digest ([a-f0-9]{16})", log("recipient"))[-1]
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
            assert "sent away" not in log("recipient")
            print(f"Joined at tick {tick} with {size:,} bytes", flush=True)
            if long_match:
                live = re.search(r"snapshot reached live play at tick ([0-9]+)", log("recipient"))
                assert live, "the joined world never reached live play"
                assert 3600 <= tick < int(live[1]) < end - 30, "not live before the last checkpoint"
                print(f"Reached live play at tick {live[1]}")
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
        check_another_world(Path(directory))
        check_join(Path(directory))
        check_join(Path(directory), slow=True)
        check_rejoin(Path(directory))
        check_image_gone_wrong(Path(directory))
        check_player_out_of_sync(Path(directory))
        check_no_image_to_give(Path(directory))
        check_image_kept(Path(directory))
        check_image_in_a_desync(Path(directory))
        check_resume(Path(directory))
        if options.large:
            check_join(Path(directory), large=True)
        if options.window:
            check_join(Path(directory), window=True)
    print("Save, load, replay, saves and replays of another world, late join, rejoin, an image gone wrong, a player out of sync, an image kept, resume and command log fallback passed")
