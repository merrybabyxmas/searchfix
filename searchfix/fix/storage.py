"""Atomic local snapshots. Never pickle a provider or extract supplied member paths."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from searchfix.fix import history
from searchfix.personalize.model import IndividualSpace
from searchfix.personalize.profile import PersonalProfile


def dump(app, path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as temp:
        root = Path(temp)
        history.write(root / "rules.json", app._log, app.rules)
        meta = dict(
            schema="searchfix/1",
            watch=app.watch,
            mode=app.mode,
            users=list(app._users),
            private=[
                name
                for name, scope in app._private.items()
                if scope.head or scope.dirty
            ],
            catalog=app.catalog is not None,
        )
        target = root / "snapshot"
        with ZipFile(target, "w", ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(meta))
            z.write(root / "rules.json", "rules.json")
            if app.catalog is not None:
                app.catalog.save(root / "catalog.npz")
                z.write(root / "catalog.npz", "catalog.npz")
            for i, name in enumerate(meta["private"]):
                scope = app._private[name]
                history.write(root / "private.json", scope._log, scope.rules)
                z.write(root / "private.json", f"private/{i}.json")
            for i, account in enumerate(app._users.values()):
                account.profile.save(root / "profile.json")
                z.write(root / "profile.json", f"users/{i}.json")
        target.chmod(0o600)
        target.replace(path)


def restore(cls, path, fn, options):
    from searchfix.api import User

    with ZipFile(path) as z, TemporaryDirectory() as temp:
        root = Path(temp)
        meta = json.loads(z.read("manifest.json"))
        if meta["schema"] != "searchfix/1" or len(set(meta["users"])) != len(
            meta["users"]
        ):
            raise ValueError("Invalid snapshot")
        catalog = None
        if meta["catalog"]:
            (root / "catalog.npz").write_bytes(z.read("catalog.npz"))
            catalog = IndividualSpace.load(root / "catalog.npz")
        options.setdefault("watch", meta["watch"])
        obj = cls(fn, catalog=catalog, mode=meta["mode"], **options)
        (root / "rules.json").write_bytes(z.read("rules.json"))
        obj._log, obj._rules = history.read(root / "rules.json")
        for i, name in enumerate(meta["users"]):
            if not catalog or not isinstance(name, str) or not name.strip():
                raise ValueError("Invalid user")
            (root / "profile.json").write_bytes(z.read(f"users/{i}.json"))
            obj._users[name] = User(
                obj, PersonalProfile.load(root / "profile.json", catalog)
            )
        for i, name in enumerate(meta.get("private", [])):
            if not isinstance(name, str) or name in obj._private:
                raise ValueError("Invalid private workspace")
            scope = obj._scope(name)
            (root / "private.json").write_bytes(z.read(f"private/{i}.json"))
            scope._log, scope._rules = history.read(root / "private.json")
        return obj
