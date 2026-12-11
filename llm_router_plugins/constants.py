"""Constants shared by more than one plugin layer."""

# The prefix of every environment variable the plugins read.  The value is a
# contract with the host rather than a name this package chose: the router's run
# script exports them - the README's LangChain section is
# `export LLM_ROUTER_LANGCHAIN_RAG_COLLECTION="${…:-…}"` - and a deployment that
# already sets `LLM_ROUTER_*` would stop being read if the prefix moved, with no
# error, because every read carries a default.  The name used to state the
# consequence rather than the content, `_DontChangeMe`, which also left four
# other modules importing a name whose leading underscore marked it as private
# to this one.
MAIN_ENV_PREFIX = "LLM_ROUTER_"
