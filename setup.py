import pathlib

from setuptools import find_packages, setup

HERE = pathlib.Path(__file__).parent

LONG_DESCRIPTION = (HERE / "README.md").read_text(encoding="utf-8")
# Stripped because the file carries its newline: left in, setuptools reports
# "Normalizing '0.1.9\n' to '0.1.9'" on every build, and the value the metadata
# is built from is not the value the version file holds.
VERSION = (HERE / ".version").read_text(encoding="utf-8").strip()

setup(
    name="radlab-llm-router-plugins",
    version=VERSION,
    description="Plugins for the LLM Router (guardrails, maskers, etc.)",
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author="RadLab.dev Team",
    author_email="hello@radlab.dev",
    url="https://github.com/radlab-dev-group/llm-router-plugins",
    license="Apache-2.0",
    packages=[
        *find_packages(exclude=("tests", "docs")),
        # The two directories that hold the shipped configuration.  Neither has
        # an __init__.py, so find_packages never sees them and setuptools warns
        # that they are "absent from the packages configuration"; their JSONs
        # reached the wheel only because include_package_data reads MANIFEST.in.
        # Naming them is the difference between the data arriving by declaration
        # and by accident.
        "llm_router_plugins.resources.knowledge",
        "llm_router_plugins.resources.routing",
    ],
    package_data={"llm_router_plugins.resources": ["*.json"]},
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=[
        "radlab-pii-classification>=0.1.0",
        # The core plugin interface is HTTP-based; every built-in plugin
        # imports it, so the client is not optional.
        "requests>=2.28",
        # FastMasker's mapping DataFrame and the Excel mapping import are
        # module-level features, not extras.
        "pandas>=1.5",
        # The routing embedder builds and normalises its vectors with numpy;
        # the ml/rag extras build on top of it.
        "numpy>=1.23",
    ],
    extras_require={
        # Shared session memory for the Codex router (optional; routing stays
        # stateless without it).
        "memory": [
            "redis>=5",
        ],
        # Semantic routing (EmbeddingRouter): CPU build of FAISS.
        "ml": [
            "faiss-cpu",
            "sentence-transformers",
            "numpy",
            "scipy",
        ],
        # Same as "ml" but with the CUDA build of FAISS.
        "ml-gpu": [
            "faiss-gpu",
            "sentence-transformers",
            "numpy",
            "scipy",
        ],
        # LangChain-based RAG utilities.
        "rag": [
            "langchain",
            "Pillow",
        ],
        # Agentic knowledge layer: the SSE client and the stream/cache backend.
        # ``sse-lib`` is the Semantic Search Engine client; the minimum version
        # is the one that added ``ignore_question_lang_detect`` to
        # ``SSEClient.search``, which the read path needs to keep the engine
        # from guessing the question's language.
        "agentic-knowledge": [
            "sse-lib>=0.1.0",
            "redis>=5",
        ],
        # The test runner and the tools whose configuration lives in
        # pyproject.toml.  Pinned at the floor a config format needs, not at a
        # release: these are development tools, and nothing imports them.
        "dev": [
            "pytest>=7",
            "black>=24",
            "ruff>=0.4",
            "pylint>=3",
            "bandit>=1.7",
            "mypy>=1.8",
            "build",
            "twine",
        ],
    },
    entry_points={
        "console_scripts": [
            "llm-router-rag-langchain="
            "llm_router_plugins.cli.plugins.utils.rag.langchain:main",
            "llm-router-agentic-kb-worker="
            "llm_router_plugins.cli.plugins.utils.agentic_knowledge.worker:main",
            "llm-router-agentic-kb-docs="
            "llm_router_plugins.cli.plugins.utils.agentic_knowledge.docs:main",
            "llm-router-agentic-kb-stats="
            "llm_router_plugins.cli.plugins.utils.agentic_knowledge.stats:main",
            "llm-router-agentic-kb-learner="
            "llm_router_plugins.cli.plugins.utils.agentic_knowledge.learner:main",
            "llm-router-agentic-kb-tune="
            "llm_router_plugins.cli.plugins.utils.agentic_knowledge.tune:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
)
