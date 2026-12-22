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

    @classmethod
    def from_bm25(cls, index, documents, *, tokenize=str.split, depth=100, **options):
        return cls(engines.bm25(index, documents, tokenize, depth), **options)

    @classmethod
    def from_dense(cls, encoder, documents, *, metric="cosine", depth=100, **options):
        """Index titles with a SentenceTransformer, TF-IDF or batch encoder."""
        from searchfix.update_model.vector import dense

        return cls(dense(encoder, documents, metric=metric, depth=depth), **options)

    @classmethod
    def from_sentence_transformer(
        cls, model, documents, *, metric="cosine", depth=100, **options
    ):
        return cls.from_dense(model, documents, metric=metric, depth=depth, **options)

    @classmethod
    def from_bert(
        cls, model, documents, *, tokenizer=None, metric="cosine", depth=100, **options
    ):
        from searchfix.update_model.towers import BertTower
        from searchfix.update_model.vector import dense

        return cls(
            dense(
                BertTower(model, tokenizer),
                documents,
                metric=metric,
                depth=depth,
                kind="bert",
            ),
            **options,
        )

    @classmethod
    def from_two_tower(
        cls,
        query_encoder,
        document_encoder,
        documents,
        *,
        metric="cosine",
        depth=100,
        **options,
    ):
        from searchfix.update_model.vector import dense

        return cls(
            dense(
                query_encoder,
                documents,
                document_encoder=document_encoder,
                metric=metric,
                depth=depth,
                kind="two_tower",
            ),
            **options,
        )

    @classmethod
    def from_hybrid(
        cls,
        index,
        documents,
        encoder,
        *,
        tokenize=str.split,
        dense_weight=0.5,
        depth=100,
        **options,
    ):
        from searchfix.update_model.vector import dense, records

        docs = records(documents)
        lexical = engines.bm25(index, docs, tokenize, depth)
        return cls(
            dense(
                encoder,
                docs,
                depth=depth,
                kind="hybrid",
                lexical=lexical,
                weight=dense_weight,
            ),
            **options,
        )

    @classmethod
    def from_faiss(
        cls, index, documents, encoder, *, depth=100, distance=None, **options
    ):
        return cls(engines.faiss(index, documents, encoder, depth, distance), **options)

    @classmethod
    def from_qdrant(
        cls, client, collection, encoder, *, depth=100, distance=None, **options
    ):
        return cls(
            engines.qdrant(client, collection, encoder, depth, distance), **options
        )

    @classmethod
    def from_elasticsearch(
        cls,
        client,
        index,
        *,
        documents=None,
        encoder=None,
        field="title",
        depth=100,
        **options,
    ):
        return cls(
            engines.elastic(client, index, field, depth, documents, encoder), **options
        )

    @classmethod
    def from_langchain(
        cls, retriever, *, documents=None, encoder=None, depth=100, **options
    ):
        return cls(engines.retriever(retriever, documents, encoder, depth), **options)

    @classmethod
    def from_llamaindex(
        cls, retriever, *, documents=None, encoder=None, depth=100, **options
    ):
        return cls(
            engines.retriever(retriever, documents, encoder, depth, llama=True),
            **options,
        )

    @classmethod
    def from_provider(
        cls, fetch, *, documents=None, encoder=None, depth=100, **options
    ):
        """Bridge a custom search function returning standard id/title rows."""
        return cls(
            engines.catalog_provider(fetch, documents, encoder, depth), **options
        )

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
    ):
        """Fit a separate local retriever from enabled preferences, without profiles."""
        from searchfix.update_model.bundle import update

        if self._key != "id" or self._adapter is not None or self._title is not None:
            raise ValueError(
                "Model export requires standard id/title records without adapters"
            )
        if not isinstance(generalize, bool) and generalize != "conservative":
            raise ValueError("generalize must be False, True or 'conservative'")
        rules = self._resolve(revision)
        if pair_encoder is not None and (not generalize or update_weights):
            raise ValueError(
                "Use pair_encoder with generalize=True or 'conservative' and a frozen backbone"
            )
        provider = update(self._fetch, rules, generalize, pair_encoder=pair_encoder)
        if update_weights:
            if isinstance(provider, engines.BM25Provider):
                raise ValueError(
                    "BM25 already updates postings. update_weights requires a BERT tower"
                )
            from searchfix.update_model.weights import fit_backbone

            provider = fit_backbone(provider, rules)
        return type(self)(provider)

    def save_pretrained(
        self,
        directory,
        *,
        generalize=False,
        revision=None,
        update_weights=False,
        pair_encoder=None,
    ):
        """Compile the selected revision and save a standalone search model."""
        from searchfix.update_model.bundle import compiled, save

        if (
            compiled(self._fetch)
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
        )
        save(model._fetch, directory)

    @classmethod
    def from_pretrained(cls, directory, **options):
        """Load a trusted local search model without its original search service."""
        from searchfix.update_model.bundle import load

        return cls(load(directory), **options)

    def studio(self, *, path=None, open_browser=True, pair_encoder=None, models=None):
        """Launch a loopback-only editor until Ctrl+C."""
        from searchfix.studio.server import launch

        launch(self, path, open_browser, pair_encoder, models)
