"""Public editor and single-user view. All rule operations use the same workspace."""

from pathlib import Path

from searchfix.fix import engines
from searchfix.fix.workspace import Workspace

MODES = {"auto": "tiered", "safe": "taper", "aggressive": "adaptive"}


class User:
    """A private profile bound to the editor's existing provider."""

    def __init__(self, editor, profile):
        self.editor = editor
        self.profile = profile

    def like(self, item):
        return self.profile.like(str(item))

    def dislike(self, item):
        return self.profile.dislike(str(item))

    def prefer(self, positive, negative):
        return self.profile.prefer(str(positive), str(negative))

    def disable(self, event):
        self.profile.disable(event)

    def enable(self, event):
        self.profile.enable(event)

    def remove(self, event):
        self.profile.remove(event)

    def __call__(self, query, *, k=10, explain=False, revision=None):
        return self.editor.personalize(
            query, self.profile, k=k, explain=explain, revision=revision
        )


class SearchFix(Workspace):
    """Edit results from a synchronous search provider."""

    def __init__(
        self, search_fn=None, *, engine=None, catalog=None, mode="auto", **options
    ):
        if engine is not None and search_fn is not None:
            raise TypeError("Supply only one search provider")
        super().__init__(engine if engine is not None else search_fn, **options)
        if mode not in MODES:
            raise ValueError("Choose auto, safe or aggressive")
        self.mode = mode
        self.catalog = catalog
        self._users = {}
        self._private = {}
        self._backend = getattr(
            self._fetch,
            "kind",
            "bm25" if isinstance(self._fetch, engines.BM25Provider) else "provider",
        )

    @classmethod
    def from_pretrained(
        cls, model, data=None, *, backend=None, id_col="id", text_col="title", **options
    ):
        """Connect a model and ordered records/DataFrame, or reopen a saved directory.

        Lists pair BM25 with an encoder. Tuples pair query and document encoders.
        Use backend="dense" for a batch callable, or "provider" for search functions.
        """
        from searchfix.fix.connect import connect

        provider, kind, workspace = connect(
            model, data, backend=backend, id_col=id_col, text_col=text_col, **options
        )
        app = cls(provider, **workspace)
        app._backend = kind
        return app

    def info(self):
        """Summarize the current provider without contacting remote services."""
        docs = getattr(self._fetch, "documents", None)
        mode = {
            "bm25": "postings",
            "dense": "projection",
            "hybrid": "projection",
            "bert": "projection",
            "two_tower": "projection",
            "faiss": "snapshot",
            "qdrant": "snapshot",
            "studio": "serving",
        }.get(self._backend, "rebuild" if docs is not None else "workspace")
        return dict(
            backend=self._backend,
            documents=None if docs is None else len(docs),
            feedback=sum(r.enabled for r in self.rules),
            update=mode,
            generalization=getattr(self._fetch, "transfer", None) is not None,
            dirty=self.dirty,
        )

    def _scope(self, name):
        if name is None:
            return self
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty user ID is required")
        if name not in self._private:

            def fetch(q):
                if name in self._users:
                    return self._users[name](q, k=getattr(self._fetch, "depth", 100))
                previous = self._last.get()
                try:
                    return Workspace.__call__(self, q)
                finally:
                    self._last.set(previous)

            scope = Workspace(fetch, key=self._key, title=self._title, watch=self.watch)
            scope._user = name
            self._private[name] = scope
        return self._private[name]

    def __call__(self, query, *, top_k=None, revision=None, user=None):
        if user is None:
            return super().__call__(query, top_k=top_k, revision=revision)
        return self._scope(user)(query, top_k=top_k, revision=revision)

    def _edit_scope(self, snapshot):
        from searchfix.fix.results import Snapshot
        from searchfix.fix.rules import StaleResult

        scope = self._scope(snapshot.user if isinstance(snapshot, Snapshot) else None)
        if not isinstance(snapshot, Snapshot) or scope._owner is not snapshot.owner:
            raise StaleResult("Refresh this ranking before editing")
        return scope

    def fix(self, query, *, prefer, over):
        from searchfix.fix.results import Snapshot

        scope = self._edit_scope(query) if isinstance(query, Snapshot) else self
        return Workspace.fix(scope, query, prefer=prefer, over=over)

    def move(self, snapshot, *, rank, to):
        return Workspace.move(self._edit_scope(snapshot), snapshot, rank=rank, to=to)

    def swap(self, snapshot, *, rank, with_rank):
        return Workspace.swap(
            self._edit_scope(snapshot), snapshot, rank=rank, with_rank=with_rank
        )

    def pin(self, snapshot, *, rank):
        return Workspace.pin(self._edit_scope(snapshot), snapshot, rank=rank)

    def remove(self, snapshot, *, rank=None):
        if rank is None:
            return super().remove(snapshot)
        return Workspace.remove(self._edit_scope(snapshot), snapshot, rank=rank)

    def commit(self, message, *, user=None):
        if user is None:
            pending = [scope for scope in self._private.values() if scope.dirty]
            if len(pending) + self.dirty > 1:
                raise ValueError("Commit private drafts with user= first")
            if pending:
                return pending[0].commit(message)
        return Workspace.commit(self._scope(user), message)

    def history(self, *, user=None):
        return Workspace.history(self._scope(user))

    def undo(self, *, user=None):
        return Workspace.undo(self._scope(user))

    def redo(self, *, user=None):
        return Workspace.redo(self._scope(user))

    def reset(self, *, user=None):
        return Workspace.reset(self._scope(user))

    def explain(self, query, *, user=None):
        return Workspace.explain(self._scope(user), query)

    def user(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty user ID is required")
        if self.catalog is None:
            raise ValueError(
                "Pass catalog=IndividualSpace.fit(...) to SearchFix to use personal ranking"
            )
        if name not in self._users:
            profile = self.catalog.personal_profile(policy=MODES[self.mode])
            self._users[name] = User(self, profile)
        return self._users[name]

    def prefer(self, query, *, positive, negative, generalize=False):
        """Optionally stage positive-utility transfers to watched queries in one transaction."""
        if not generalize:
            return super().prefer(query, positive=positive, negative=negative)
        if not self.watch:
            raise ValueError("Set watch=[...] before generalizing")
        rules, last = self.rules, self._last.get()
        try:
            diff = super().prefer(query, positive=positive, negative=negative)
            self.auto_apply()
            return diff
        except Exception:
            self._rules = rules
            self._last.set(last)
            raise

    def save(self, path):
        """JSON stores rules only. A .sfix bundle also includes private profiles."""
        if Path(path).suffix.lower() == ".sfix":
            from searchfix.fix.storage import dump

            return dump(self, path)
        return super().save(path)

    @classmethod
    def load(cls, path, search_fn=None, *, engine=None, **options):
        if (search_fn is None) == (engine is None):
            raise TypeError("Supply exactly one search provider")
        fn = engine if engine is not None else search_fn
        if Path(path).suffix.lower() == ".sfix":
            from searchfix.fix.storage import restore

            return restore(cls, path, fn, options)
        return super().load(path, fn, **options)

    @property
    def index(self):
        """Underlying scoring index of a local model, before workspace edits."""
        from searchfix.update_model.vector import VectorIndex

        if isinstance(self._fetch, engines.BM25Provider):
            return self._fetch.index
        if isinstance(self._fetch, VectorIndex):
            return self._fetch
        raise TypeError("Use update_model() to build a local index first")

    def update_model(
        self,
        *,
        generalize=False,
        revision=None,
        update_weights=False,
        pair_encoder=None,
        mode=None,
    ):
        """Fit a separate local retriever from enabled preferences, without profiles."""
        from searchfix.update_model.bundle import update

        if self._key != "id" or self._adapter is not None or self._title is not None:
            raise ValueError(
                "Model export requires standard id/title records without adapters"
            )
        if not isinstance(generalize, bool) and generalize != "conservative":
            raise ValueError("generalize must be False, True or 'conservative'")
        if mode is not None:
            if mode not in ("safe", "adaptive"):
                raise ValueError("mode must be 'safe' or 'adaptive'")
            if not generalize:
                generalize = True
            if pair_encoder is None:
                from searchfix.update_model.ranking import DEFAULT_MODEL

                pair_encoder = DEFAULT_MODEL
        rules = self._resolve(revision)
        if pair_encoder is not None and (not generalize or update_weights):
            raise ValueError(
                "Use pair_encoder with generalize=True or 'conservative' and a frozen backbone"
            )
        provider = update(
            self._fetch,
            rules,
            generalize,
            pair_encoder=pair_encoder,
            mode=mode or "safe",
        )
        if update_weights:
            if isinstance(provider, engines.BM25Provider):
                raise ValueError(
                    "BM25 already updates postings. update_weights requires a BERT tower"
                )
            from searchfix.update_model.weights import fit_backbone

            provider = fit_backbone(provider, rules)
        display = {(r.query, r.prefer): r for r in getattr(self._fetch, "policies", ())}
        display.update({(r.query, r.prefer): r for r in rules if r.action})
        provider.policies = tuple(display.values())
        return type(self)(provider)

    def save_pretrained(
        self,
        directory,
        *,
        generalize=False,
        revision=None,
        update_weights=False,
        pair_encoder=None,
        mode=None,
    ):
        """Compile the selected revision and save a standalone search model."""
        from searchfix.update_model.bundle import compiled, save

        if (
            mode is None
            and compiled(self._fetch)
            and not self._resolve(revision)
            and not update_weights
            and pair_encoder is None
            and self._key == "id"
            and self._adapter is None
            and self._title is None
        ):
            return save(self._fetch, directory)
        model = self.update_model(
            generalize=generalize,
            revision=revision,
            update_weights=update_weights,
            pair_encoder=pair_encoder,
            mode=mode,
        )
        save(model._fetch, directory)

    def studio(self, *, path=None, open_browser=True, pair_encoder=None, models=None):
        """Launch a loopback-only editor until Ctrl+C."""
        from searchfix.studio.server import launch

        launch(self, path, open_browser, pair_encoder, models)
