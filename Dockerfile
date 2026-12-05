# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# dowsedb — containerized, install-free image
#
# The image bundles the `dowsedb` CLI (src/dowsedb/cli.py) as its entrypoint,
# so no local Python install is needed to index or search:
#
#   # Index a corpus + queries and batch-search them in one shot, writing
#   # index.db and run.trec into ./data on the host:
#   docker run --rm -v "$PWD/data":/data dowsedb
#
#   # Query an index.db that already exists in ./data:
#   docker run --rm -v "$PWD/data":/data dowsedb search "some query" --mode hybrid
#
#   # Drop into a Python shell with dowsedb importable instead:
#   docker run --rm -it -v "$PWD/data":/data --entrypoint python3 dowsedb
#
# See the "Docker" section in README.md for the full walkthrough of the
# `auto`/`index`/`search`/`batch-search` subcommands and their DOWSEDB_*
# environment variables.
#
# Build:  docker build -t dowsedb .
# ---------------------------------------------------------------------------

FROM python:3.15-slim-trixie

WORKDIR /build

# Copy only what's needed to resolve/build the package first, so dependency
# layers are cached even when application code below changes.
COPY pyproject.toml MANIFEST.in README.md LICENSE ./
COPY src ./src

# Build arg lets you opt into the extras (dense/eval/all) at image-build
# time, e.g. `docker build --build-arg EXTRAS=all -t dowsedb .`. Defaults to
# "" (lexical/BM25 + vector search, matching the "pip install dowsedb" base
# install) to keep the image small: `dense`/`all` pull in
# sentence-transformers -> torch, and PyPI's default torch wheel bundles a
# full CUDA/NVIDIA runtime (multiple GB) that a CPU-only container never
# uses. When dense/all is requested, install the CPU-only torch build first
# so the CUDA packages are never pulled in the first place.
ARG EXTRAS=""
RUN python -m pip install --no-cache-dir --upgrade pip \
    && case ",$EXTRAS," in \
         *,dense,*|*,all,*) \
           pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu ;; \
       esac \
    && if [ -n "$EXTRAS" ]; then \
         pip install --no-cache-dir ".[$EXTRAS]"; \
       else \
         pip install --no-cache-dir .; \
       fi

WORKDIR /

# Everything dowsedb reads/writes at runtime — input JSONL, the SQLite
# index, TREC run files — lives under /data, meant to be bind-mounted from
# the host (`-v "$PWD/data":/data`) so it survives past `docker run --rm`.
WORKDIR /data

ENTRYPOINT ["dowsedb"]

# With no arguments, `docker run dowsedb` runs the environment-driven
# pipeline: index ./documents.jsonl / ./queries.jsonl if present (relative
# to WORKDIR, i.e. /data), then either batch-search whatever queries ended
# up stored or answer a single DOWSEDB_QUERY — see `dowsedb auto --help` and
# cli.py's module docstring. Override to run any other subcommand, e.g.
# `docker run --rm -v "$PWD/data":/data dowsedb search "..." --mode hybrid`.
CMD ["auto"]
